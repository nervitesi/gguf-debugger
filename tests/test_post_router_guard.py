"""Real pre-index coverage failures and full CPU/Metal logit controls."""
import asyncio
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_moe
from gguf_debugger.jobs import native_command, TraceJobs
from gguf_debugger.logits import compare_runs, compare_observation
from gguf_debugger.path_model import export_path_model, materialize_path_model
from gguf_debugger.provenance import source_stat
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import iter_events

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


class PostRouterArgumentTests(unittest.TestCase):
    def test_invalid_mode_combinations_never_spawn(self):
        with tempfile.TemporaryDirectory() as root:
            jobs = TraceJobs("/usr/bin/true", root)
            with patch("gguf_debugger.jobs.subprocess.Popen") as popen:
                for options in ({"route_guard_mode":"wrong"}, {"route_guard_mode":True},
                                {"route_guard_mode":"post_router", "interactive":True},
                                {"route_guard_mode":"post_router", "defer_routing_capture":True},
                                {"route_guard_mode":"post_router", "adapters":["unused.gguf"]}):
                    with self.assertRaises(ValueError): jobs.start("unused.gguf", "Hello", **options)
                popen.assert_not_called()
            jobs.close()


@unittest.skipUnless(NATIVE, "Build native collectors and set GGUF_DEBUG_NATIVE")
class PostRouterGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.native = Path(NATIVE).resolve()
        self.post = self.native.with_name("gguf-trace-postrouter")
        if not self.post.is_file(): self.skipTest("Build gguf-trace-postrouter")
        self.source = self.fixture("source.gguf")
        self.counter = 0

    def fixture(self, name, **options):
        return write_tiny_moe(self.root/name, nonzero_ffn=True, nonzero_attention=True,
                              experts_used=2, layers=2, vary_embeddings=True, **options)

    def run_native(self, model, backend, *, guard=True, capture=False, mode="post_router", extra=()):
        self.counter += 1; trace = self.root/f"run-{self.counter}.jsonl"
        with GGUF(model) as header:
            path = header._meta_scalar("debugger.path.schema") == "1"
            compact = header._meta_scalar("general.architecture") == "qwen2moe_path"
        command = native_command(str(self.native), model, "Hello", trace, n_predict=0, ctx_size=128,
                                 gpu_layers=0 if backend=="cpu" else 99, filters=["ffn_moe_topk-"],
                                 max_events=128, max_tensor_bytes=65536, max_total_bytes=262144,
                                 no_trace=not capture, save_tensor_data=capture, replay_token_ids=[3,4],
                                 route_guard_mode=mode, audit_routing=guard and not path,
                                 require_path_guard=path, compact_path=compact)
        result = subprocess.run([*command, "--save-logits", *extra], capture_output=True, text=True, timeout=30)
        return trace, result

    def successful(self, *args, **kwargs):
        trace, result = self.run_native(*args, **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)
        return trace

    def verify_guard(self, trace, *, compact=False, captured=0, scale=0):
        events = list(iter_events(trace)); run, summary = events[0], events[-1]
        self.assertEqual(run["route_guard_mode"], "post_router"); self.assertTrue(run["path_guard_enabled"])
        self.assertEqual(run["route_guard_timing"], "after_router_before_local_index_or_expert_product")
        self.assertEqual(run["route_guard_exact_scale"], scale)
        for key in ("post_router_queued", "post_router_validated", "path_guard_checks"): self.assertEqual(summary[key], 6)
        self.assertEqual(summary["expert_nodes_authorized"], 18); self.assertEqual(summary["local_maps_authorized"], 6 if compact else 0)
        checks = [event for event in events if event["event"]=="route_check"]
        self.assertEqual(len(checks), 6)
        for event in checks:
            self.assertEqual(event["check_timing"], run["route_guard_timing"])
            self.assertEqual(event["router_terminal"]["op"], "SCALE" if scale not in (0,1) else "GET_ROWS")
            self.assertEqual(event["original_ids"]["op"], "VIEW")
        tensors = [event for event in events if event["event"]=="tensor"]
        self.assertEqual(len(tensors), captured)
        for event in tensors:
            self.assertFalse(event["capture_partial"]); self.assertEqual(event["tensor_id"], event["observation_trigger_route_source_id"])

    def test_guard_and_route_capture_preserve_ordinary_cpu_and_metal_logits(self):
        stamp = source_stat(self.source)
        for backend in ("cpu", "metal"):
            with self.subTest(backend=backend):
                legacy = self.successful(self.source, backend, guard=False, mode="immediate")
                control = self.successful(self.source, backend, guard=False)
                guarded = self.successful(self.source, backend)
                observed = self.successful(self.source, backend, capture=True)
                self.verify_guard(guarded); self.verify_guard(observed, captured=6)
                self.assertEqual(Path(str(legacy)+".logits.bin").read_bytes(), Path(str(control)+".logits.bin").read_bytes())
                result = compare_runs(control, [guarded]); self.assertTrue(all(r["candidates"][0]["max_abs"]<=1e-5 for r in result["rows"]))
                result = compare_observation(observed, guarded); self.assertLessEqual(result["max_abs"], 1e-5); self.assertTrue(result["all_argmax_identical"])
                if backend=="metal":
                    measurement = next(e for e in iter_events(guarded) if e["event"]=="measurement")
                    self.assertTrue(any(b["type"].startswith("MTL0") and b["model_bytes"]>0 for b in measurement["runtime_buffers"]))
                with self.assertRaisesRegex(ValueError, "configuration"): compare_runs(legacy, [guarded])
        self.assertEqual(source_stat(self.source), stamp)

    def test_compact_and_materialized_paths_match_full_model_on_both_backends(self):
        routing = self.successful(self.source, "cpu", capture=True)
        compact, expanded = self.root/"compact.gguf", self.root/"expanded.gguf"
        export_path_model([routing], self.source, compact); materialize_path_model(compact, expanded)
        for backend in ("cpu", "metal"):
            control = self.successful(self.source, backend, guard=False)
            for model in (compact, expanded):
                with self.subTest(backend=backend, model=model.name):
                    candidate = self.successful(model, backend)
                    self.verify_guard(candidate, compact=model==compact)
                    compared = compare_runs(control, [candidate])
                    self.assertTrue(all(row["candidates"][0]["max_abs"]<=1e-5 for row in compared["rows"]))
                    self.assertTrue(all(row["reference_argmax_token_id"]==row["candidates"][0]["argmax_token_id"] for row in compared["rows"]))
                    if model==compact:
                        observed = self.successful(model,backend,capture=True)
                        self.verify_guard(observed,compact=True,captured=6)
                        self.assertLessEqual(compare_observation(observed,candidate)["max_abs"],1e-5)

    def test_capture_cap_cannot_disable_guard_checks(self):
        trace = self.successful(self.source,"metal",capture=True,extra=("--max-events","1"))
        self.verify_guard(trace,captured=1)
        summary = list(iter_events(trace))[-1]
        self.assertEqual(summary["post_router_captures_skipped_by_event_cap"],5)

    def test_missing_expert_exits_before_local_index_and_product_even_with_zero_capture_budget(self):
        routing = self.successful(self.source, "cpu", capture=True)
        compact = self.root/"bad-compact.gguf"; export_path_model([routing], self.source, compact)
        with GGUF(compact) as header:
            _, start, end = header.metadata_value_ranges()["debugger.path.experts"]
            mapping = json.loads(header._meta_scalar("debugger.path.experts"))
        self.assertEqual(mapping[0], [0,2]); mapping[0] = [0,1]
        replacement = json.dumps(mapping, separators=(",", ":")).encode()
        self.assertEqual(len(replacement), end-start-8)
        with compact.open("r+b") as file: file.seek(start+8); file.write(replacement)
        for backend in ("cpu", "metal"):
            trace, result = self.run_native(compact, backend, extra=("--max-events","0","--max-total-bytes","0"))
            self.assertEqual(result.returncode, 86, result.stderr)
            events = list(iter_events(trace)); failure = events[-1]
            self.assertEqual(failure["event"], "error"); self.assertIn("missing expert 2 in block 0", failure["message"])
            self.assertEqual(failure["failure_stage"], "post_router_guard"); self.assertTrue(failure["before_unvalidated_expert_or_local_index"])
            self.assertEqual(failure["expert_nodes_authorized"], 0); self.assertEqual(failure["local_maps_authorized"], 0)
            self.assertFalse(any(e["event"] in ("token","logits","summary","tensor") for e in events))

    def test_guard_uses_runtime_scale_when_qwen_loader_ignores_declared_metadata(self):
        for scale in (1.25, struct.unpack("<f", struct.pack("<f",1.0000001))[0]):
            source = self.fixture(f"scaled-{scale}.gguf", expert_scale=scale)
            for backend in ("cpu", "metal"):
                with self.subTest(scale=scale, backend=backend):
                    control = self.successful(source, backend, guard=False)
                    guarded = self.successful(source, backend)
                    self.verify_guard(guarded, scale=0)
                    self.assertEqual(next(iter_events(guarded))["route_guard_declared_scale"], scale)
                    result = compare_runs(control, [guarded])
                    self.assertTrue(all(row["candidates"][0]["max_abs"]<=1e-5 for row in result["rows"]))

    def test_native_dependencies_and_incompatible_modes(self):
        test = subprocess.run([str(self.native.with_name("gguf-postrouter-test"))], capture_output=True, text=True, timeout=10)
        self.assertEqual(test.returncode, 0, test.stderr)
        rejected = subprocess.run([str(self.post), "--model","unused.gguf", "--route-guard-mode","post_router","--interactive"], capture_output=True,text=True,timeout=10)
        self.assertNotEqual(rejected.returncode,0); self.assertIn("passive",rejected.stderr)

    def test_real_mcp_exposes_passive_compact_guard_and_source_control(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        routing = self.successful(self.source,"cpu",capture=True)
        compact = self.root/"compact.gguf"; export_path_model([routing],self.source,compact)
        async def check():
            params = StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),"--work",str(self.root/"mcp"),"--native",str(self.native)],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    for tool, source, options in (("trace_start",self.source,{"audit_routing":True,"route_guard_mode":"post_router"}),("path_model_trace_start",compact,{})):
                        response = await session.call_tool(tool,{"file":str(source),"prompt":"Hello","n_predict":0,"ctx_size":128,"replay_token_ids":[3,4],"no_trace":True,"save_logits":True,**options})
                        self.assertFalse(response.isError,response.content)
                        job = response.structuredContent
                        for _ in range(300):
                            status = await session.call_tool("job_status",{"job_id":job["job_id"]}); state=status.structuredContent
                            if state["state"] not in ("running","paused"):break
                            await asyncio.sleep(.01)
                        self.assertEqual(state["state"],"completed",state)
                        self.verify_guard(Path(state["trace_path"]),compact=source==compact)
        asyncio.run(check())
