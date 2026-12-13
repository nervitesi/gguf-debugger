"""Channel masks target live vectors, with native identity and EOG controls."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import unittest

from fixture_gguf import write_tiny_moe
from gguf_debugger.channels import channel_ranges
from gguf_debugger.jobs import TraceJobs
from gguf_debugger.laboratory import Laboratory
from gguf_debugger.path_model import export_path_model
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import iter_events,_read_activation

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


class ChannelBoundsTests(unittest.TestCase):
    def test_intervals_have_bounded_disjoint_integer_semantics(self):
        self.assertEqual(channel_ranges(((0,3),(3,5)),8),[[0,3],[3,5]])
        for invalid in ([],[[0,0]],[[-1,2]],[[3,2]],[[0,4],[3,5]],[[4,5],[0,2]],
                        [[False,2]],[[0,9]],[[0,1,2]],[[i,i+1] for i in range(33)]):
            with self.assertRaises(ValueError):channel_ranges(invalid,8)


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for channel interventions")
class ChannelNativeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.model=write_tiny_moe(self.root/"base.gguf",nonzero_ffn=True,experts_used=2,layers=2)
        with GGUF(self.model) as model:
            embedding=model.tensor("token_embd.weight");head=model.tensor("output.weight")
            routers=[model.tensor(f"blk.{i}.ffn_gate_inp.weight") for i in (0,1)]
        with self.model.open("r+b") as handle:
            for token,values in ((69,[-1,.1]),(70,[.1,1])):
                handle.seek(embedding["file_offset"]+token*32*4);handle.write(struct.pack("<32f",*values,*([0]*30)))
            for tensor in routers:
                handle.seek(tensor["file_offset"]);handle.write(struct.pack("<96f",.3,.5,*([0]*30),*([0]*32),1,*([0]*31)))
            handle.seek(head["file_offset"]+2*32*4);handle.write(struct.pack("<32f",1,*([0]*31)))
        self.digest=hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.jobs=TraceJobs(str(Path(NATIVE).resolve()),self.root/"jobs");self.addCleanup(self.jobs.close)

    def pause(self,job,after=-1):
        for _ in range(1000):
            state=self.jobs.status(job)
            if state["state"]=="paused" and state["debug"]["pause_id"]>after:return state["debug"]
            self.assertIn(state["state"],("running","paused"),state);time.sleep(.01)
        self.fail("No new native pause")

    def start(self,model=None,gpu=0,compact=False,node="ffn_moe_up-0",prompt="Hi A B"):
        job=self.jobs.start(model or self.model,prompt,interactive=True,breakpoints=[node],n_predict=0,ctx_size=128,
            gpu_layers=gpu,filters=[node,"ffn_moe_topk"],save_tensor_data=True,max_tensor_bytes=65536,
            max_total_bytes=1024**2,compact_path=compact,require_path_guard=compact)
        return job["job_id"],self.pause(job["job_id"])

    def finish(self,job,node):
        self.jobs.node_command(job,node["pause_id"],until_token=True)
        for _ in range(1000):
            state=self.jobs.status(job)
            if state["state"] not in ("running","paused"):break
            time.sleep(.01)
        self.assertEqual(state["state"],"completed",state)
        path=Path(state["trace_path"]);return path,list(iter_events(path))

    def verify(self,path,events,ranges,factor,expert_ids=None,slot=None):
        edits=[e for e in events if e["event"]=="debug_edit"];self.assertEqual(len(edits),1)
        edit=edits[0];selection=edit["selection"]
        pair=[next((i,e) for i,e in enumerate(events) if e.get("event_index")==edit[k]) for k in ("before_tensor_event_index","after_tensor_event_index")]
        width,slots=pair[0][1]["shape"][:2]
        values=[_read_activation(path,i,e,events[0]["tensor_data_byte_order"],0,e["captured_bytes"]//4)["values"] for i,e in pair]
        selected=0;changed=0
        for i,(a,b) in enumerate(zip(*values)):
            match=any(start<=i%width<stop for start,stop in ranges)
            if expert_ids is not None:match &= selection["routing_original_ids"][i//width] in expert_ids
            if slot is not None:match &= i//width%slots==slot
            expected=a*factor if match else a
            self.assertEqual(struct.pack("<f",expected),struct.pack("<f",b));selected+=match;changed+=a!=b
        self.assertGreater(changed,0);self.assertEqual(selection["matched_elements"],selected)
        self.assertEqual(selection["channel_ranges"],ranges);self.assertEqual(selection["channel_axis"],0)
        self.assertEqual(selection["matched_channels_per_vector"],sum(end-start for start,end in ranges))
        return selection

    def test_expert_channels_follow_swapped_slots_across_rows_on_cpu_and_metal(self):
        ranges=[[1,4],[9,12]]
        for gpu in (0,99):
            job,node=self.start(gpu=gpu);self.assertEqual(node["channel_count"],32)
            self.jobs.node_command(job,node["pause_id"],factor=-.5,expert_ids=[2],channel_ranges=ranges)
            edited=self.pause(job,node["pause_id"]);self.assertIsNone(edited["edit_error"])
            self.jobs.node_command(job,node["pause_id"],factor=-.5,expert_ids=[2],channel_ranges=ranges)
            path,events=self.finish(job,edited);selection=self.verify(path,events,ranges,-.5,[2])
            snapshots=[e for e in events if e.get("name")=="ffn_moe_up-0" and e["event"]=="tensor"]
            self.assertEqual({e["buffer_backend"] for e in snapshots},{"MTL0" if gpu else "CPU"})
            slots,rows=selection["routing_shape"];self.assertGreater(rows,1)
            self.assertEqual({i%slots for i,e in enumerate(selection["routing_original_ids"]) if e==2},{0,1})
            self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_compact_ids_absent_experts_slot_and_dense_products_keep_other_channels(self):
        routes=self.root/"routes.jsonl"
        result=subprocess.run([NATIVE,"--model",str(self.model),"--prompt","Hi B","--output",str(routes),
                               "--ctx-size","128","--n-predict","0","--filter","ffn_moe_topk","--save-tensor-data"],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        compact=self.root/"compact.gguf";export_path_model([routes],self.model,compact)
        for gpu in (0,99):
            ranges=[[0,8],[24,32]];job,node=self.start(compact,gpu,True,prompt="Hi B")
            self.jobs.node_command(job,node["pause_id"],factor=0,expert_ids=[2],channel_ranges=ranges)
            edited=self.pause(job,node["pause_id"]);path,events=self.finish(job,edited)
            selection=self.verify(path,events,ranges,0,[2]);self.assertEqual(selection["routing_matrix_id_space"],"compact_local")
            job,node=self.start(compact,gpu,True,prompt="Hi B")
            self.jobs.node_command(job,node["pause_id"],factor=0,expert_ids=[1],channel_ranges=ranges)
            edited=self.pause(job,node["pause_id"]);self.assertEqual(edited["edit_result"]["status"],"not_selected")
            self.assertEqual(edited["edit_result"]["matched_elements"],0)
            path,events=self.finish(job,edited);self.assertFalse(any(e["event"]=="debug_edit" for e in events))
        for slot,node_name in ((0,"ffn_moe_up-0"),(None,"ffn_up-0")):
            job,node=self.start(node=node_name);kwargs={} if slot is None else {"expert_slot":slot}
            self.jobs.node_command(job,node["pause_id"],factor=.25,channel_ranges=[[2,6]],**kwargs)
            edited=self.pause(job,node["pause_id"]);self.assertIsNone(edited["edit_error"])
            path,events=self.finish(job,edited);self.verify(path,events,[[2,6]],.25,slot=slot)

    def test_stale_native_identity_invalid_intervals_and_retries_never_write(self):
        job,node=self.start()
        for ranges in ([],[[0,33]],[[0,5],[4,6]],[[True,3]]):
            with self.assertRaises(ValueError):self.jobs.node_command(job,node["pause_id"],factor=0,channel_ranges=ranges)
        for field in ("expected_pause","expected_epoch","expected_tensor_id","channel_ranges"):
            packet={"factor":0,"channel_ranges":[[1,3]],"expected_pause":node["pause_id"],
                    "expected_epoch":node["graph_epoch"],"expected_tensor_id":node["tensor_id"]}
            packet[field]=[[0,33]] if field=="channel_ranges" else packet[field]+1
            process=self.jobs.jobs[job]["process"];process.stdin.write(("scale_channels "+json.dumps(packet)+"\n").encode());process.stdin.flush()
            node=self.pause(job,node["pause_id"]);self.assertTrue(node["edit_error"])
            self.assertFalse(any(e["event"]=="debug_edit" for e in iter_events(self.jobs.trace_path(job))))
        self.jobs.node_command(job,node["pause_id"],factor=.5,expert_ids=[2],channel_ranges=[[1,3]])
        edited=self.pause(job,node["pause_id"]);path,events=self.finish(job,edited);self.verify(path,events,[[1,3]],.5,[2])

    def test_all_prediction_schedule_accepts_terminal_eog_and_bounds_trial_products(self):
        lab=Laboratory(self.root/"labs",self.jobs,[self.root]);self.addCleanup(lab.close)
        lid=lab.create("Channels on all computed predictions")["lab_id"]
        lab.add_case(lid,{"id":"known","prompt":"Hi B","expected":"A","split":"development","group":"fixture",
                         "verifier":"exact","oracle":{"kind":"human","verified_by":"untrained fixture"}})
        lab.freeze(lid);lab.register(lid,"base",self.model)
        for kwargs in ({"steps":[0],"all_prediction_steps":True},{"channel_groups":[]},{"channel_groups":[[[0,33]]]},
                       {"channel_groups":[[[0,8]],[[8,16]]],"expert_groups":[[0],[1],[2]],"factors":[0,.25,.5]},
                       {"capture_bytes":True},{"capture_bytes":65535}):
            args={"blocks":[0],"steps":[0],"factors":[0],"component":"moe_up","n_predict":4,**kwargs}
            with self.assertRaises(ValueError):lab.causal_decode_start(lid,"base","known",**args)
        run=lab.causal_decode_start(lid,"base","known",[0],[],[0],component="moe_up",expert_groups=[[2]],
              channel_groups=[[[0,8]],[[8,16]]],all_prediction_steps=True,n_predict=4,capture_bytes=65536)
        for _ in range(1000):
            state=lab.status(lid,run["run_id"])
            if state["state"]!="running":break
            time.sleep(.01)
        self.assertEqual(state["state"],"completed",state);self.assertTrue(state["controls_validated"],state)
        self.assertEqual(state["total"],4)
        for record in state["records"]:
            self.assertNotEqual(record["result"],"failed",record)
            self.assertTrue(record["schedule_completed"])
            self.assertTrue(record["post_eog_unexecuted"])
            self.assertEqual(record["unreached"],[])
            self.assertLessEqual(Path(record["trace"]+".data.bin").stat().st_size,65536)
        self.assertEqual(state["records"][-1]["edits"][0]["selection"]["channel_ranges"],[[8,16]])
