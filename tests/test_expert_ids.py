"""Original expert identities follow actual routed rows, including compact IDs."""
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
from gguf_debugger.jobs import TraceJobs
from gguf_debugger.laboratory import Laboratory
from gguf_debugger.path_model import export_path_model
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import iter_events, _read_activation

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for actual routed expert editing")
class OriginalExpertTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.model=write_tiny_moe(self.root/"source.gguf",nonzero_ffn=True,experts_used=2,layers=2)
        with GGUF(self.model) as model:
            embedding=model.tensor("token_embd.weight")
            router=[model.tensor(f"blk.{i}.ffn_gate_inp.weight") for i in (0,1)]
            head=model.tensor("output.weight")
        with self.model.open("r+b") as file:
            for token,values in [(69,[-1,.1]),(70,[.1,1])]:
                file.seek(embedding["file_offset"]+token*32*4)
                file.write(struct.pack("<32f",*values,*([0]*30)))
            for tensor in router:
                file.seek(tensor["file_offset"])
                file.write(struct.pack("<96f",.3,.5,*([0]*30),*([0]*32),1,*([0]*31)))
            file.seek(head["file_offset"]+2*32*4);file.write(struct.pack("<32f",1,*([0]*31)))
        self.digest=hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.jobs=TraceJobs(str(Path(NATIVE).resolve()),self.root/"work");self.addCleanup(self.jobs.close)

    def pause(self,job,after=-1):
        for _ in range(1000):
            status=self.jobs.status(job)
            if status["state"]=="paused" and status["debug"]["pause_id"]>after:return status["debug"]
            self.assertIn(status["state"],("running","paused"),status)
            time.sleep(.01)
        self.fail("Native node did not pause")

    def edit(self,model,gpu,prompt,ids,compact=False):
        started=self.jobs.start(model,prompt,interactive=True,breakpoints=["ffn_moe_gate-0"],n_predict=0,
            ctx_size=128,gpu_layers=gpu,threads=4,save_logits=True,save_tensor_data=True,
            filters=["ffn_moe_gate-0","ffn_moe_topk"],max_events=256,max_tensor_bytes=1024*1024,
            max_total_bytes=4*1024*1024,compact_path=compact,require_path_guard=compact)
        job=started["job_id"];node=self.pause(job)
        self.assertEqual(node["original_expert_count"],3)
        for invalid in ([3],[-1],[True],[2,2]):
            with self.assertRaises(ValueError):self.jobs.node_command(job,node["pause_id"],factor=.5,expert_ids=invalid)
        self.jobs.node_command(job,node["pause_id"],factor=.5,expert_ids=ids)
        edited=self.pause(job,node["pause_id"])
        self.assertIsNone(edited["edit_error"],edited)
        self.jobs.node_command(job,node["pause_id"],factor=.5,expert_ids=ids)  # Retry must not edit twice.
        self.jobs.node_command(job,edited["pause_id"],until_token=True)
        for _ in range(1000):
            state=self.jobs.status(job)
            if state["state"] not in ("running","paused"):break
            time.sleep(.01)
        self.assertEqual(state["state"],"completed",state)
        events=list(iter_events(state["trace_path"]))
        return Path(state["trace_path"]),events,edited["edit_result"]

    def assert_mask(self,trace,events,expert_ids):
        edits=[e for e in events if e["event"]=="debug_edit"]
        self.assertEqual(len(edits),1)
        edit=edits[0];selection=edit["selection"]
        pair=[next((i,e) for i,e in enumerate(events) if e.get("event_index")==edit[key]) for key in
              ("before_tensor_event_index","after_tensor_event_index")]
        values=[_read_activation(trace,i,e,events[0]["tensor_data_byte_order"],0,e["captured_bytes"]//4)["values"] for i,e in pair]
        width=pair[0][1]["shape"][0];before,after=values
        for i,(a,b) in enumerate(zip(before,after)):
            expected=a*.5 if selection["routing_original_ids"][i//width] in expert_ids else a
            self.assertEqual(struct.pack("<f",b),struct.pack("<f",expected))
        self.assertGreater(sum(a!=b for a,b in zip(before,after)),0)
        self.assertEqual(selection["matched_elements"],width*sum(e in expert_ids for e in selection["routing_original_ids"]))
        return selection

    def test_original_id_changes_only_its_vectors_across_rows_and_slots(self):
        for gpu in (0,99):
            trace,events,selection=self.edit(self.model,gpu,"Hi A B",[2])
            selection=self.assert_mask(trace,events,[2])
            slots,rows=selection["routing_shape"]
            self.assertGreater(rows,1)
            self.assertEqual({i%slots for i,e in enumerate(selection["routing_original_ids"]) if e==2},{0,1})
            self.assertTrue(any(2 not in selection["routing_original_ids"][i*slots:(i+1)*slots] for i in range(rows)))
            self.assertEqual(selection["expert_ids"],[2]);self.assertEqual(selection["unselected_expert_ids"],[])
            self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_compact_local_indices_map_to_original_ids_and_absent_ids_skip(self):
        routes=self.root/"routes.jsonl"
        result=subprocess.run([NATIVE,"--model",str(self.model),"--prompt","Hi B","--output",str(routes),
            "--gpu-layers","0","--ctx-size","128","--n-predict","0","--filter","ffn_moe_topk",
            "--save-tensor-data"],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        compact=self.root/"compact.gguf";packed=export_path_model([routes],self.model,compact)
        self.assertEqual(packed["expert_ids"][0],[0,2])
        for gpu in (0,99):
            trace,events,selection=self.edit(compact,gpu,"Hi B",[2],compact=True)
            selection=self.assert_mask(trace,events,[2])
            self.assertEqual(set(selection["routing_matrix_ids"]),{0,1})
            self.assertEqual(set(selection["routing_original_ids"]),{0,2})
            self.assertEqual(selection["routing_matrix_id_space"],"compact_local")
            trace,events,selection=self.edit(compact,gpu,"Hi B",[1],compact=True)
            self.assertEqual(selection["status"],"not_selected");self.assertEqual(selection["matched_elements"],0)
            self.assertEqual(selection["unselected_expert_ids"],[1])
            self.assertFalse(any(e["event"]=="debug_edit" for e in events))
            self.assertEqual(sum(e["event"]=="debug_edit_skipped" for e in events),1)

    def test_lab_reports_unselected_and_partial_original_expert_groups(self):
        lab=Laboratory(self.root/"labs",self.jobs,[self.root]);self.addCleanup(lab.close)
        lid=lab.create("Original expert group reachability")["lab_id"]
        lab.add_case(lid,{"id":"known","prompt":"Hi B","expected":"A","split":"development","group":"one",
                         "verifier":"exact","oracle":{"kind":"human","verified_by":"untrained fixture"}})
        lab.freeze(lid);lab.register(lid,"base",self.model)
        for groups in ([],[[3]],[[True]],[[2,2]]):
            with self.assertRaises(ValueError):
                lab.causal_decode_start(lid,"base","known",[0],[0],[.5],expert_groups=groups,n_predict=4)
        with self.assertRaises(ValueError):
            lab.causal_decode_start(lid,"base","known",[0],[0],[.5],slots=[0],expert_groups=[[2]],n_predict=4)
        run=lab.causal_decode_start(lid,"base","known",[0],[0],[.5],expert_groups=[[2],[1],[0,2],[0,1]],n_predict=4,capture_bytes=65536)
        for _ in range(1000):
            state=lab.status(lid,run["run_id"])
            if state["state"]!="running":break
            time.sleep(.01)
        self.assertEqual(state["state"],"completed",state);self.assertTrue(state["controls_validated"],state)
        rows={tuple(r["expert_ids"]):r for r in state["records"] if r["kind"]=="intervention"}
        self.assertEqual(rows[(1,)]["result"],"not_reached")
        self.assertEqual(rows[(1,)]["edits"],[]);self.assertEqual(len(rows[(1,)]["skipped_edits"]),1)
        self.assertEqual(rows[(0,1)]["result"],"partially_reached")
        self.assertEqual(rows[(0,1)]["unreached_experts"],[{"step":0,"node":"ffn_moe_gate-0","expert_id":1}])
        self.assertEqual(rows[(2,)]["unreached_experts"],[]);self.assertEqual(rows[(0,2)]["unreached_experts"],[])
