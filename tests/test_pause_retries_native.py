"""Real CPU/Metal and MCP retries after cached weight inspection."""
import asyncio
import json
import os
import sys
import unittest

import test_live_guard as fixture
from gguf_debugger.traces import iter_events

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for real pause-retry regressions")
class NativePauseRetryTests(unittest.TestCase):
    setUp=fixture.LiveGuardTests.setUp
    wait=fixture.LiveGuardTests.wait
    node=fixture.LiveGuardTests.node
    finish=fixture.LiveGuardTests.finish

    def start(self,gpu,mode="post_router_live"):
        state=self.jobs.start(self.model,"Hello",interactive=True,breakpoints=["ffn_moe_gate-0"],n_predict=0,
                              ctx_size=128,gpu_layers=gpu,filters=["ffn_moe_topk-"],save_tensor_data=True,
                              save_logits=True,max_total_bytes=1024**2,route_guard_mode=mode,
                              audit_routing=mode=="post_router_live")
        return state["job_id"]

    def test_cached_cursor_applies_one_edit_and_rejects_consumed_pauses_cpu_metal(self):
        for gpu in (0,99):
            for mode in ("immediate","post_router_live"):
                with self.subTest(gpu=gpu,mode=mode):
                    job=self.start(gpu,mode);node=self.node(job);pid=self.jobs.jobs[job]["process"].pid
                    options={"expert_id":2,"row_start":2,"row_count":3,"column_count":32}
                    first=self.jobs.weight_view(job,expected_pause=node["pause_id"],**options)
                    self.assertEqual(first["weight_view"]["output_buffer_backend"],"MTL0" if gpu else "CPU")
                    second=self.jobs.weight_view(job,expected_pause=first["pause_id"],expert_id=2,row_start=6,column_count=32)
                    cached=self.jobs.weight_view(job,expected_pause=node["pause_id"],**options)
                    self.assertTrue(cached["cache_hit"]);self.assertTrue(cached["snapshot_is_current"])
                    self.assertEqual(cached["pause_id"],second["pause_id"])
                    self.assertEqual(cached["snapshot_pause_id"],first["pause_id"])
                    for stale in (node["pause_id"],first["pause_id"]):
                        with self.assertRaisesRegex(ValueError,"consum"):
                            self.jobs.node_command(job,stale,factor=.5,expert_ids=[2])
                    receipt=self.jobs.node_command(job,cached["pause_id"],factor=.5,expert_ids=[2])
                    retry=self.jobs.node_command(job,cached["pause_id"],factor=.5,expert_ids=[2])
                    self.assertFalse(receipt["command_receipt"]["retry"]);self.assertTrue(retry["command_receipt"]["retry"])
                    with self.assertRaises(ValueError):self.jobs.node_command(job,cached["pause_id"],factor=0,expert_ids=[2])
                    edited=self.node(job,after=cached["pause_id"])
                    self.assertIsNone(edited["edit_error"]);self.assertEqual(edited["activation_revision"],1)
                    after=self.jobs.weight_view(job,expected_pause=edited["pause_id"],**options)
                    for before,changed in zip(first["weight_view"]["rows"],after["weight_view"]["rows"]):
                        self.assertEqual(changed["observed_output"],before["observed_output"]*.5)
                        self.assertEqual(changed["weights"],before["weights"])
                    history=self.jobs.weight_view(job,expected_pause=node["pause_id"],**options)
                    self.assertFalse(history["snapshot_is_current"]);self.assertIsNone(history["pause_id"])
                    self.assertEqual(self.jobs.jobs[job]["process"].pid,pid)
                    trace=self.finish(job,after);edits=[e for e in iter_events(trace) if e["event"]=="debug_edit"]
                    self.assertEqual(len(edits),1);self.assertEqual(edits[0]["selection"]["channel_ranges"],[[0,32]])
                    completed=self.jobs.node_command(job,cached["pause_id"],factor=.5,expert_ids=[2])
                    self.assertEqual(completed["state"],"completed");self.assertTrue(completed["command_receipt"]["retry"])

    def test_native_rejects_wrong_pause_epoch_and_tensor_for_full_or_expert_edits(self):
        for gpu in (0,99):
            job=self.start(gpu);ready=self.node(job);process=self.jobs.jobs[job]["process"]
            for field,selection in (("expected_pause",{}),("expected_epoch",{"expert_ids":[2]}),("expected_tensor_id",{"expert_slot":0})):
                before=ready["pause_id"]
                packet={"factor":0,"channel_ranges":[[0,32]],"expected_pause":before,
                        "expected_epoch":ready["graph_epoch"],"expected_tensor_id":ready["tensor_id"],**selection}
                packet[field]+=1
                process.stdin.write(("scale_channels "+json.dumps(packet)+"\n").encode());process.stdin.flush()
                ready=self.node(job,after=before)
                self.assertIn("stale",ready["edit_error"]);self.assertEqual(ready["activation_revision"],0)
                self.assertFalse(any(e["event"]=="debug_edit" for e in iter_events(self.jobs.trace_path(job))))
            self.jobs.node_command(job,ready["pause_id"],factor=.5,expert_slot=0)
            edited=self.node(job,after=ready["pause_id"]);self.assertIsNone(edited["edit_error"])
            trace=self.finish(job,edited)
            self.assertEqual(sum(e["event"]=="debug_edit" for e in iter_events(trace)),1)

    def test_stdio_mcp_reports_conflicts_and_accepts_the_cached_current_cursor(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),"--work",str(self.root/"mcp"),"--native",str(self.native)],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    async def call(tool,args):
                        response=await session.call_tool(tool,args);self.assertFalse(response.isError,response.content);return response.structuredContent
                    async def wait(job,predicate):
                        for _ in range(500):
                            state=await call("job_status",{"job_id":job})
                            if predicate(state):return state
                            self.assertIn(state["state"],("running","paused"),state);await asyncio.sleep(.01)
                        self.fail("The same MCP worker did not reach the requested state")
                    for gpu in (0,99):
                        started=await call("debug_start",{"file":str(self.model),"prompt":"Hello","max_steps":0,"ctx_size":128,"gpu_layers":gpu,
                            "route_guard_mode":"post_router_live","breakpoints":["ffn_moe_gate-0"]})
                        job=started["job_id"];state=await wait(job,lambda s:s["state"]=="paused");node=state["debug"]
                        options={"job_id":job,"expert_id":2,"row_start":2,"row_count":2,"column_count":32}
                        first=await call("debug_weight_view",{**options,"expected_pause":node["pause_id"]})
                        second=await call("debug_weight_view",{**options,"expected_pause":first["pause_id"],"row_start":6})
                        cached=await call("debug_weight_view",{**options,"expected_pause":node["pause_id"]})
                        self.assertEqual(cached["pause_id"],second["pause_id"]);self.assertTrue(cached["cache_hit"])
                        rejected=await session.call_tool("debug_modify",{"job_id":job,"expected_pause":first["pause_id"],"factor":.5})
                        self.assertTrue(rejected.isError)
                        request={"job_id":job,"expected_pause":cached["pause_id"],"factor":.5}
                        submitted=await call("debug_modify",request);repeated=await call("debug_modify",request)
                        self.assertFalse(submitted["command_receipt"]["retry"]);self.assertTrue(repeated["command_receipt"]["retry"])
                        conflict=await session.call_tool("debug_modify",{**request,"factor":0});self.assertTrue(conflict.isError)
                        state=await wait(job,lambda s:s["state"]=="paused" and s["debug"]["pause_id"]>cached["pause_id"])
                        self.assertEqual(state["debug"]["activation_revision"],1)
                        history=await call("debug_weight_view",{**options,"expected_pause":node["pause_id"]})
                        self.assertFalse(history["snapshot_is_current"]);self.assertIsNone(history["pause_id"])
                        resume={"job_id":job,"expected_pause":state["debug"]["pause_id"],"until_token":True}
                        await call("debug_continue",resume);await wait(job,lambda s:s["state"]=="completed")
                        receipt=await call("debug_continue",resume);self.assertTrue(receipt["command_receipt"]["retry"])
                        edits=await call("trace_events",{"job_id":job,"kind":"debug_edit"});self.assertEqual(len(edits["items"]),1)
        asyncio.run(check())
