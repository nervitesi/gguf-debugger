"""Fixed-token replay and observation comparisons through the actual MCP/native path."""
import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_llama
from gguf_debugger.jobs import TraceJobs, native_command
from gguf_debugger.logits import compare_observation
from gguf_debugger.provenance import source_stat

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


class ReplayArgumentTests(unittest.TestCase):
    def test_explicit_ids_are_bounded_and_separate_from_text_or_generation(self):
        args = ("/usr/bin/true", "/tmp/unused-model.gguf", "A", "/tmp/unused-trace.jsonl")
        command = native_command(*args, n_predict=0, replay_token_ids=[22, 15, 22])
        self.assertEqual(command.count("--replay-token"), 3)
        start = command.index("--replay-token")
        self.assertEqual(command[start:start+7], ["--replay-token", "22", "--replay-token", "15",
                                                "--replay-token", "22", "--no-replay-compare"])
        for tokens in ([], [True], [-1], [2**31], [1]*65, "70"):
            with self.assertRaisesRegex(ValueError, "explicit replay"):
                native_command(*args, n_predict=0, replay_token_ids=tokens)
        with self.assertRaisesRegex(ValueError, "explicit replay"):
            native_command(*args, n_predict=1, replay_token_ids=[22])
        with self.assertRaisesRegex(ValueError, "explicit replay"):
            native_command(*args, n_predict=0, replay_token_ids=[22], replay_text="7")


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE for actual observation replay checks")
class ObservationReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = write_tiny_llama(self.root/"base.gguf")
        self.jobs = TraceJobs(str(Path(NATIVE).resolve()), self.root/"jobs"); self.addCleanup(self.jobs.close)

    def pair(self):
        import time
        paths = []
        for no_trace in (False, True):
            s = self.jobs.start(self.model, "Hello", n_predict=0, replay_token_ids=[3,76],
                no_trace=no_trace, save_tensor_data=not no_trace, save_logits=True)
            for _ in range(2000):
                if s["state"] != "running": break
                time.sleep(.005); s = self.jobs.status(s["job_id"])
            self.assertEqual(s["state"], "completed", s)
            paths.append(Path(s["trace_path"]))
        return paths

    def test_every_row_compares_and_weight_config_edits_and_nonfinite_values_are_rejected(self):
        a,b = self.pair(); result = compare_observation(a,b)
        self.assertEqual([r["phase"] for r in result["rows"]], ["prefill","decode","decode"])
        self.assertEqual(result["max_abs"], 0); self.assertTrue(result["all_argmax_identical"])
        original = b.read_text(); events = [json.loads(line) for line in original.splitlines()]
        events[0]["threads"] += 1
        b.write_text("".join(json.dumps(e)+"\n" for e in events))
        with self.assertRaisesRegex(ValueError, "configuration"): compare_observation(a,b)
        events = [json.loads(line) for line in original.splitlines()]
        other = self.root/"same-bytes.gguf"; other.write_bytes(self.model.read_bytes())
        events[0]["source_files"][0].update(path=str(other), stat=source_stat(other))
        b.write_text("".join(json.dumps(e)+"\n" for e in events))
        with self.assertRaisesRegex(ValueError, "weights"): compare_observation(a,b)
        b.write_text(original)
        with self.assertRaisesRegex(ValueError, "tracing on"): compare_observation(b,a)
        events = [json.loads(line) for line in original.splitlines()]
        events.insert(-1, {"event":"debug_edit"})
        b.write_text("".join(json.dumps(e)+"\n" for e in events))
        with self.assertRaisesRegex(ValueError, "activation edits"): compare_observation(a,b)
        b.write_text(original)
        sidecar = Path(str(b)+".logits.bin")
        with sidecar.open("r+b") as f: f.write(struct.pack("<f", float("nan")))
        with self.assertRaisesRegex(ValueError, "Nonfinite"): compare_observation(a,b)

    def test_real_mcp_exposes_fixed_ids_and_compares_observation_controls(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    async def call(name,args):
                        r=await session.call_tool(name,args);self.assertFalse(r.isError,r.content)
                        return r.structuredContent or json.loads(r.content[0].text)
                    ids=[]
                    for no_trace in (False,True):
                        s=await call("trace_start",{"file":str(self.model),"prompt":"Hello","n_predict":0,
                            "replay_token_ids":[3,76],"save_logits":True,"no_trace":no_trace,"save_tensor_data":not no_trace})
                        ids.append(s["job_id"])
                        for _ in range(2000):
                            if s["state"]!="running":break
                            await asyncio.sleep(.005);s=await call("job_status",{"job_id":s["job_id"]})
                        self.assertEqual(s["state"],"completed",s)
                    result=await call("debug_compare_observation",{"observed_job_id":ids[0],"control_job_id":ids[1]})
                    self.assertEqual(len(result["rows"]),3);self.assertEqual(result["max_abs"],0)
                    self.assertTrue(result["all_argmax_identical"])
        asyncio.run(check())
