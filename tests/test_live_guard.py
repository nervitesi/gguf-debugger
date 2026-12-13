"""Guarded live weight tiles, edits, exact points and fixed CPU/Metal decode."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_moe
from gguf_debugger import live_guard
from gguf_debugger.jobs import TraceJobs, native_command
from gguf_debugger.logits import _read_index, _read_row
from gguf_debugger.path_model import export_path_model
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import iter_events
from gguf_debugger.weight_view import WeightDirectory

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


class LiveGuardArgumentTests(unittest.TestCase):
    def test_points_are_exact_bounded_and_outside_router(self):
        for name in ("ffn_moe_up-0","ffn_moe_gate-1","ffn_moe_down-255"):
            self.assertTrue(live_guard.product_name(name))
        for name in ("ffn_moe_topk-0","ffn_moe_argsort-0","ffn_moe_weights-0","ffn_moe_gate-01",
                     "ffn_moe_gate-256","ffn_moe_gate-1 (reshaped)","ffn_moe_gate",None):
            self.assertFalse(live_guard.product_name(name))
            with self.assertRaises(ValueError):live_guard.breakpoints([name])
        self.assertEqual(live_guard.filters(None),["ffn_moe_topk-"])

    def test_invalid_live_requests_never_spawn_a_worker(self):
        with tempfile.TemporaryDirectory() as root:
            jobs=TraceJobs("/usr/bin/true",root)
            with patch("gguf_debugger.jobs.subprocess.Popen") as popen:
                for options in ({"breakpoints":["ffn_moe_topk-0"]},{"breakpoints":["ffn_moe_gate"]},
                                {"breakpoints":["ffn_moe_gate-0"],"filters":["ffn_moe_argsort"]},
                                {"breakpoints":["ffn_moe_gate-0"],"no_trace":True},
                                {"breakpoints":["ffn_moe_gate-0"],"adapters":["unused.gguf"]},
                                {"breakpoints":["ffn_moe_gate-0"],"defer_routing_capture":True}):
                    with self.assertRaises(ValueError):
                        jobs.start("unused.gguf","Hello",interactive=True,audit_routing=True,route_guard_mode=live_guard.MODE,**options)
                with self.assertRaisesRegex(ValueError,"active.*guard"):
                    jobs.start("unused.gguf","Hello",route_guard_mode=live_guard.MODE)
                popen.assert_not_called()
            jobs.close()


@unittest.skipUnless(NATIVE,"Build the live collector and set GGUF_DEBUG_NATIVE")
class LiveGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.native=Path(NATIVE).resolve();self.live=self.native.with_name("gguf-trace-postrouter-live")
        if not self.live.is_file():self.skipTest("Build gguf-trace-postrouter-live")
        self.model=write_tiny_moe(self.root/"source.gguf",nonzero_ffn=True,nonzero_attention=True,
                                  experts_used=2,layers=2,vary_embeddings=True)
        self.digest=hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.jobs=TraceJobs(str(self.native),self.root/"jobs");self.addCleanup(self.jobs.close);self.counter=0

    def wait(self,job,predicate):
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            state=self.jobs.status(job)
            if predicate(state):return state
            self.assertIn(state["state"],("running","paused"),state);time.sleep(.005)
        self.fail("The same live worker did not reach its expected state")

    def node(self,job,step=0,after=-1):
        return self.wait(job,lambda s:s["state"]=="paused" and s["debug"].get("pause_kind")=="node"
                         and s["debug"]["step"]==step and s["debug"]["pause_id"]>after)["debug"]

    def start(self,gpu,model=None,steps=2,point="ffn_moe_gate-1",max_events=128):
        source=model or self.model
        with GGUF(source) as header:compact=header._meta_scalar("general.architecture")=="qwen2moe_path"
        state=self.jobs.start(source,"Hello",interactive=True,breakpoints=[point],n_predict=steps,ctx_size=128,
                              gpu_layers=gpu,filters=["ffn_moe_topk-"],save_tensor_data=True,save_logits=True,
                              max_events=max_events,max_total_bytes=1024**2,route_guard_mode=live_guard.MODE,
                              compact_path=compact,require_path_guard=compact,audit_routing=not compact)
        return state["job_id"]

    def control(self,gpu,*,replay=True,capture=False):
        self.counter+=1;trace=self.root/f"control-{self.counter}.jsonl"
        command=native_command(str(self.native),self.model,"Hello",trace,n_predict=0,ctx_size=128,gpu_layers=gpu,
                               no_trace=not capture,save_tensor_data=capture,filters=["ffn_moe_topk-"],
                               replay_token_ids=[3,4] if replay else None,audit_routing=capture,
                               route_guard_mode="post_router" if capture else "immediate")
        result=subprocess.run([*command,"--save-logits"],text=True,capture_output=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr);return trace

    def compact(self):
        trace=self.control(0,capture=True);compact=self.root/"compact.gguf"
        export_path_model([trace],self.model,compact);return compact

    def equal_logits(self,reference,candidate):
        left,right=(_read_index(trace) for trace in (reference,candidate))
        for key in ("prompt_token_ids","threads","ctx_size","gpu_layers_requested"):
            self.assertEqual(left[1][key],right[1][key])
        self.assertEqual([(r["input_token_id"],r["input_position"]) for r in left[2]],[(r["input_token_id"],r["input_position"]) for r in right[2]])
        with left[3].open("rb") as a,right[3].open("rb") as b:
            for _ in left[2]:
                x,y=(_read_row(f,260,"little") for f in (a,b))
                self.assertLessEqual(max(abs(u-v) for u,v in zip(x,y)),1e-5)
                self.assertEqual(max(range(260),key=x.__getitem__),max(range(260),key=y.__getitem__))

    def tile(self,job,node,model,expert=None):
        request={"expected_pause":node["pause_id"],"row_start":2,"row_count":3,"column_count":32}
        if expert is not None:request["expert_id"]=expert
        result=self.jobs.weight_view(job,**request);view=result["weight_view"]
        self.assertEqual(view["status"],"observed");self.assertTrue(result["snapshot_is_current"])
        self.assertFalse(result["cache_hit"]);self.assertLessEqual(view["budget_bytes_used"],65536)
        run=next(iter_events(self.jobs.trace_path(job)));mapping=WeightDirectory().locate(run,view,lambda p:Path(p).resolve())
        self.assertEqual(mapping["status"],"mapped")
        with GGUF(model) as header:tensor=header.tensor(view["weight_name"])
        with Path(model).open("rb") as f:
            for row,mapped in zip(view["rows"],mapping["rows"]):
                offset=tensor["file_offset"]+(view["matrix_expert_id"]*32+row["output_channel"])*128
                self.assertEqual(mapped["row_file_offset"],offset);f.seek(offset)
                self.assertEqual(row["weights"],list(struct.unpack("<32f",f.read(128))))
        cached=self.jobs.weight_view(job,**request)
        self.assertTrue(cached["cache_hit"]);self.assertEqual(cached["weight_view"],view)
        return result

    def finish(self,job,ready):
        self.jobs.node_command(job,ready["pause_id"],until_token=True)
        state=self.wait(job,lambda s:s["state"] not in ("running","paused"))
        self.assertEqual(state["state"],"completed",state);return Path(state["trace_path"])

    def read_fixed_decode(self,gpu,model=None,point="ffn_moe_gate-1",expert=None):
        model=model or self.model;job=self.start(gpu,model=model,point=point);pid=self.jobs.jobs[job]["process"].pid
        for step in range(3):
            node=self.node(job,step);self.assertEqual(node["name"],point);self.assertEqual(node["op"],"MUL_MAT_ID")
            result=self.tile(job,node,model,expert)
            if expert is not None:self.assertEqual(result["weight_view"]["original_expert_id"],expert)
            if model!=self.model:self.assertEqual(result["weight_view"]["routing_matrix_id_space"],"compact_local")
            self.assertEqual(self.jobs.jobs[job]["process"].pid,pid)
            self.jobs.node_command(job,result["pause_id"],until_token=True)
            if step<2:
                self.wait(job,lambda s:s["state"]=="paused" and s["debug"].get("pause_kind")=="token" and s["debug"]["step"]==step)
                self.jobs.step(job,step,token_id=[3,4][step])
        state=self.wait(job,lambda s:s["state"] not in ("running","paused"));self.assertEqual(state["state"],"completed",state)
        trace=Path(state["trace_path"]);events=list(iter_events(trace));summary=events[-1]
        self.assertEqual(sum(e["event"]=="run" for e in events),1);self.assertEqual(sum(e["event"]=="debug_weight_view" for e in events),3)
        self.assertEqual(summary["path_guard_checks"],6);self.assertEqual(summary["expert_nodes_authorized"],18)
        self.assertFalse(any(e["event"]=="debug_edit" for e in events));return trace

    def test_live_tiles_preserve_every_fixed_decode_logit_on_cpu_and_metal(self):
        for gpu in (0,99):
            with self.subTest(gpu=gpu):
                control=self.control(gpu);trace=self.read_fixed_decode(gpu);self.equal_logits(control,trace)
                run=next(iter_events(trace));self.assertEqual(run["breakpoint_match"],"exact_ffn_product_name")
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_compact_live_tiles_keep_original_labels_and_local_offsets(self):
        compact=self.compact()
        for gpu in (0,99):
            with self.subTest(gpu=gpu):
                trace=self.read_fixed_decode(gpu,compact,point="ffn_moe_gate-0",expert=2)
                views=[e["weight_view"] for e in iter_events(trace) if e["event"]=="debug_weight_view"]
                self.assertTrue(all(v["matrix_expert_id"]==1 for v in views))
                self.equal_logits(self.control(gpu),trace)

    def test_activation_edit_updates_the_view_and_reload_restores_original_logits(self):
        for gpu in (0,99):
            with self.subTest(gpu=gpu):
                control=self.control(gpu,replay=False);job=self.start(gpu,steps=0,point="ffn_moe_gate-0");node=self.node(job)
                before=self.tile(job,node,self.model,2);self.jobs.node_command(job,before["pause_id"],factor=0,expert_ids=[2],channel_ranges=[[2,5]])
                edited=self.node(job,after=before["pause_id"]);self.assertEqual(edited["activation_revision"],1)
                after=self.tile(job,edited,self.model,2)
                for a,b in zip(before["weight_view"]["rows"],after["weight_view"]["rows"]):
                    self.assertEqual(b["observed_output"],0);self.assertEqual(a["weights"],b["weights"])
                history=self.jobs.weight_view(job,expected_pause=node["pause_id"],expert_id=2,row_start=2,row_count=3,column_count=32)
                self.assertTrue(history["cache_hit"]);self.assertFalse(history["snapshot_is_current"])
                trace=self.finish(job,after)
                self.assertNotEqual(Path(str(control)+".logits.bin").read_bytes(),Path(str(trace)+".logits.bin").read_bytes())
                reload=self.start(gpu,steps=0);node=self.node(reload);restored=self.finish(reload,node);self.equal_logits(control,restored)
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_capture_cap_keeps_live_inspection_and_coverage_checks_active(self):
        job=self.start(99,steps=0,max_events=1);node=self.node(job);self.assertTrue(node["event_cap_reached"])
        view=self.tile(job,node,self.model);trace=self.finish(job,view);summary=list(iter_events(trace))[-1]
        self.assertEqual(summary["tensor_events"],1);self.assertEqual(summary["path_guard_checks"],2)
        self.assertEqual(summary["expert_nodes_authorized"],6)

    def test_stale_live_epoch_is_rejected_before_reading_and_the_same_pause_recovers(self):
        for gpu in (0,99):
            job=self.start(gpu,steps=0);node=self.node(job)
            packet={"expected_pause":node["pause_id"],"expected_epoch":node["graph_epoch"]+1,
                    "expected_tensor_id":node["tensor_id"],"row_start":0,"row_count":1,"column_start":0,"column_count":8}
            process=self.jobs.jobs[job]["process"]
            process.stdin.write(("inspect_weights "+json.dumps(packet)+"\n").encode());process.stdin.flush()
            rejected=self.node(job,after=node["pause_id"])
            self.assertIn("stale",rejected["weight_view_error"])
            self.assertEqual(rejected["captured_bytes"],node["captured_bytes"])
            self.assertEqual(rejected["activation_revision"],0)
            self.assertFalse(any(e["event"]=="debug_weight_view" for e in iter_events(self.jobs.trace_path(job))))
            recovered=self.tile(job,rejected,self.model);self.finish(job,recovered)

    def test_missing_compact_expert_fails_before_any_live_pause_or_expert_product(self):
        compact=self.compact()
        with GGUF(compact) as model:_,start,end=model.metadata_value_ranges()["debugger.path.experts"]
        with compact.open("r+b") as f:
            f.seek(start+8);original=f.read(end-start-8);self.assertEqual(original,b"[[0,2],[0,1]]")
            f.seek(start+8);f.write(b"[[0,1],[0,1]]")
        for gpu in (0,99):
            job=self.start(gpu,model=compact,steps=0,point="ffn_moe_gate-0")
            state=self.wait(job,lambda s:s["state"] not in ("running","paused"))
            self.assertEqual(state["returncode"],86,state)
            events=list(iter_events(state["trace_path"]));error=events[-1]
            self.assertEqual(error["expert_nodes_authorized"],0);self.assertEqual(error["local_maps_authorized"],0)
            self.assertFalse(any(e["event"] in ("debug_ready","debug_weight_view","token","logits") for e in events))

    def test_native_exact_match_and_router_interior_rejection(self):
        helper=subprocess.run([str(self.native.with_name("gguf-live-guard-test"))],capture_output=True,text=True,timeout=10)
        self.assertEqual(helper.returncode,0,helper.stderr)
        result=subprocess.run([str(self.live),"--model","unused.gguf","--interactive","--audit-routing","--breakpoint","ffn_moe_topk-0"],capture_output=True,text=True,timeout=10)
        self.assertNotEqual(result.returncode,0);self.assertIn("exact FFN product",result.stderr)

    def test_actual_mcp_defaults_open_a_guarded_weight_pause_for_source_and_compact(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        compact=self.compact()
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),"--work",str(self.root/"mcp"),"--native",str(self.native)],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    async def call(tool,args):
                        result=await session.call_tool(tool,args);self.assertFalse(result.isError,result.content);return result.structuredContent
                    for tool,file in (("debug_start",self.model),("path_model_debug_start",compact)):
                        started=await call(tool,{"file":str(file),"prompt":"Hello","max_steps":0,"ctx_size":128,"route_guard_mode":live_guard.MODE,"save_logits":True} if tool=="debug_start" else {"file":str(file),"prompt":"Hello","max_steps":0,"ctx_size":128,"route_guard_mode":live_guard.MODE})
                        for _ in range(300):
                            state=await call("job_status",{"job_id":started["job_id"]})
                            if state["state"]=="paused":break
                            self.assertEqual(state["state"],"running",state);await asyncio.sleep(.01)
                        self.assertEqual(state["debug"]["name"],"ffn_moe_gate-1")
                        view=await call("debug_weight_view",{"job_id":started["job_id"],"expected_pause":state["debug"]["pause_id"]})
                        self.assertEqual(view["file_mapping"]["status"],"mapped");self.assertTrue(view["snapshot_is_current"])
                        await call("debug_continue",{"job_id":started["job_id"],"expected_pause":view["pause_id"],"until_token":True})
                        for _ in range(300):
                            state=await call("job_status",{"job_id":started["job_id"]})
                            if state["state"]=="completed":break
                            self.assertEqual(state["state"],"running",state);await asyncio.sleep(.01)
                        self.assertEqual(state["state"],"completed",state)
                        events=list(iter_events(state["trace_path"]));self.assertTrue(events[0]["path_guard_enabled"])
                        self.assertEqual(events[-1]["path_guard_checks"],2)
        asyncio.run(check())
