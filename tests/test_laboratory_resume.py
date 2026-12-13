"""Terminal development runs resume missing trials without repeating negative results."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_moe
from gguf_debugger.jobs import TraceJobs
from gguf_debugger.laboratory import Laboratory,_atomic

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for native cohort recovery")
class LaboratoryResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.model=write_tiny_moe(self.root/"base.gguf",nonzero_ffn=True)
        self.work=self.root/"jobs";self.jobs=TraceJobs(str(Path(NATIVE).resolve()),self.work);self.addCleanup(self.jobs.close)
        self.lab=Laboratory(self.work/"laboratory",self.jobs,[self.root]);self.addCleanup(self.lab.close)
        self.lid=self.lab.create("resume fixture")["lab_id"]
        for i,prompt in enumerate(("A","B","C")):
            self.lab.add_case(self.lid,{"id":f"case{i}","prompt":prompt,"expected":"unused fixture answer","split":"development",
                "group":f"fixture:{i}","verifier":"exact","oracle":{"kind":"human","verified_by":"native integration fixture"}})
        self.lab.freeze(self.lid);self.lab.register(self.lid,"base",self.model)

    def wait(self,run):
        for _ in range(2000):
            state=self.lab.status(self.lid,run)
            if state["state"]!="running":return state
            time.sleep(.01)
        self.fail("Native resume fixture did not finish")

    def partial(self):
        original=self.lab._event
        def stop(lid,kind,**values):
            original(lid,kind,**values)
            if kind=="case_completed":self.lab.running[values["run_id"]][1].set()
        with patch.object(self.lab,"_event",side_effect=stop):
            run=self.lab.start(self.lid,["base"],n_predict=2,paired_order_seed=17)["run_id"];state=self.wait(run)
        self.assertEqual(state["state"],"cancelled");self.assertEqual(state["completed"],1)
        self.assertEqual(state["records"][0]["result"],"incorrect")
        return run,state

    def test_resume_keeps_incorrect_completed_trial_and_executes_only_missing_pairs(self):
        run,old=self.partial();first=old["records"][0];digest=hashlib.sha256(Path(first["trace"]).read_bytes()).hexdigest()
        seen=[];start=self.jobs.start
        def handled(status):
            seen.append(Path(status["trace_path"]).stem)
            return {"file":str(Path(status["trace_path"]).with_suffix(".log")),"handled_before_next_trial":True}
        def checked_start(*args,**kwargs):
            self.assertEqual(len(seen),len(self.jobs.jobs),"A new native trial started before the previous completed log was handled")
            return start(*args,**kwargs)
        self.lab.completed_log_handler=handled
        with patch.object(self.jobs,"start",side_effect=checked_start):
            resumed=self.lab.resume(self.lid,run);self.assertEqual(resumed["remaining"],2)
            state=self.wait(run)
        self.assertEqual(state["state"],"completed");self.assertEqual(state["completed"],3);self.assertEqual(len(seen),3)
        self.assertEqual(state["records"][0],first);self.assertEqual(len(self.jobs.jobs),3)
        self.assertEqual(hashlib.sha256(Path(first["trace"]).read_bytes()).hexdigest(),digest)
        self.assertEqual(len({(r["candidate"],r["case_id"],r["repeat"]) for r in state["records"]}),3)
        with self.assertRaisesRegex(ValueError,"terminal"):
            self.lab.resume(self.lid,run)

    def test_wrong_binary_changed_candidate_and_low_space_do_not_repeat_a_trial(self):
        run,state=self.partial()
        with self.assertRaisesRegex(ValueError,"SHA256"):self.lab.resume(self.lid,run,"0"*64)
        self.lab.min_free_bytes=shutil.disk_usage(self.work).free+1024**3
        self.lab.resume(self.lid,run);failed=self.wait(run)
        self.assertEqual(failed["state"],"failed");self.assertEqual(failed["completed"],1);self.assertEqual(len(self.jobs.jobs),1)
        self.lab.min_free_bytes=0
        with self.model.open("ab") as handle:handle.write(b"changed")
        with self.assertRaisesRegex(ValueError,"changed"):self.lab.resume(self.lid,run)
        self.assertEqual(len(self.jobs.jobs),1)

    def test_real_mcp_resumes_legacy_partial_run_with_explicit_native_digest(self):
        try:
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:self.skipTest("Install MCP SDK for stdio recovery")
        run,state=self.partial();native=state.pop("native_sha256")
        _atomic(self.work/"laboratory"/self.lid/"runs"/(run+".json"),state)
        first=state["records"][0]
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.work),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    rejected=await session.call_tool("lab_resume",{"lab_id":self.lid,"run_id":run})
                    self.assertTrue(rejected.isError)
                    response=await session.call_tool("lab_resume",{"lab_id":self.lid,"run_id":run,"expected_native_sha256":native})
                    self.assertFalse(response.isError,response.content)
                    for _ in range(1000):
                        reply=await session.call_tool("lab_status",{"lab_id":self.lid,"run_id":run})
                        body=reply.structuredContent or json.loads(reply.content[0].text)
                        if body["state"]!="running":break
                        await asyncio.sleep(.01)
                    self.assertEqual(body["state"],"completed");self.assertEqual(body["completed"],3)
                    self.assertEqual(body["records"][0],first)
        asyncio.run(check())
