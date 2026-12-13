"""A real causal decoder from compact weights, with nonzero attention/logits."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import struct
import sys
import unittest
from unittest.mock import patch
import tempfile

from fixture_gguf import write_tiny_moe
from gguf_debugger.logits import compare_runs
from gguf_debugger.capture_compare import compare_captures
from gguf_debugger.path_model import export_path_model, materialize_path_model
from gguf_debugger.coverage import plan_path_model
from gguf_debugger.reader import GGUF
from gguf_debugger.routing import moe_routing

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE to enable real path model execution")
class PathModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = write_tiny_moe(self.root / "untrained.gguf", nonzero_ffn=True, nonzero_attention=True)
        self.reference = self.root / "reference.jsonl"
        result = self.run_native(self.source, self.reference)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.compact, self.expanded = self.root / "compact.gguf", self.root / "expanded.gguf"

    def run_native(self, model, output, *extra, replay=True):
        command = [NATIVE, "--model", str(model), "--prompt", "Hello", "--output", str(output),
                   "--gpu-layers", "0", "--filter", "ffn_moe_topk", "--no-replay-compare"]
        if replay:
            command += ["--replay-token", "3", "--replay-token", "4", "--save-tensor-data", "--save-logits"]
        else:
            command += ["--n-predict", "2"]
        return subprocess.run([*command, *extra], text=True, capture_output=True, timeout=30)

    def pack(self):
        report = export_path_model([self.reference], self.source, self.compact)
        materialize_path_model(self.compact, self.expanded)
        return report

    def test_recomputes_nonzero_logits_from_tokens_and_rebuilds_kv_without_original(self):
        self.pack()
        candidate = self.root / "candidate.jsonl"
        result = self.run_native(self.expanded, candidate, "--require-path-guard")
        self.assertEqual(result.returncode, 0, result.stderr)
        comparison = compare_runs(self.reference, [candidate])
        self.assertEqual(len(comparison["rows"]), 3)
        self.assertTrue(any(abs(row["reference_argmax_logit"]) > .00001 for row in comparison["rows"]))
        self.assertEqual(max(row["candidates"][0]["max_abs"] for row in comparison["rows"]), 0)
        capture_result = compare_captures(self.reference, candidate)
        self.assertEqual(capture_result["different_tensors"], 0)
        self.assertEqual(capture_result["compared_tensors"], 3)
        events = [json.loads(line) for line in candidate.read_text().splitlines()]
        self.assertTrue(events[0]["path_guard_enabled"])
        self.assertEqual(events[-1]["path_guard_checks"], 3)
        self.source.rename(self.root / "source-offline.gguf")
        independent = self.root / "independent.jsonl"
        result = self.run_native(self.expanded, independent, "--require-path-guard")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(str(independent)+".logits.bin").read_bytes(), Path(str(candidate)+".logits.bin").read_bytes())

    def test_tensor_comparison_detects_a_changed_capture_with_unchanged_logits(self):
        self.pack()
        candidate = self.root / "candidate.jsonl"
        result = self.run_native(self.expanded, candidate, "--require-path-guard")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in candidate.read_text().splitlines()]
        first = next(row for row in rows if row.get("event") == "tensor")
        with Path(str(candidate)+".data.bin").open("r+b") as handle:
            handle.seek(first["data_offset_bytes"])
            handle.write(struct.pack("<i", 1))
        result = compare_captures(self.reference, candidate)
        self.assertEqual(result["different_tensors"], 1)
        self.assertEqual(result["tensor_rows"][0]["max_abs"], 1)
        self.assertTrue(all(row["candidates"][0]["max_abs"] == 0 for row in result["logits"]["rows"]))

    def test_copies_selected_matrices_scaffold_and_tokenizer_exactly(self):
        report = self.pack()
        self.assertEqual(report["expert_ids"], [[2]])
        self.assertLess(report["bytes"], report["source_bytes"])
        with GGUF(self.source) as source, GGUF(self.compact) as compact, GGUF(self.expanded) as expanded:
            self.assertEqual(source.tokenizer_fingerprint(), compact.tokenizer_fingerprint())
            self.assertEqual(source.tokenizer_fingerprint(), expanded.tokenizer_fingerprint())
            with self.source.open("rb") as a, self.expanded.open("rb") as b:
                for item in source.tensors()["items"]:
                    destination = expanded.tensor(item["name"])
                    if "_exps.weight" in item["name"]:
                        size = item["nbytes"] // 3
                        a.seek(item["file_offset"] + 2*size)
                        b.seek(destination["file_offset"] + 2*size)
                        self.assertEqual(a.read(size), b.read(size))
                        b.seek(destination["file_offset"])
                        self.assertEqual(b.read(2*size), bytes(2*size))
                    else:
                        a.seek(item["file_offset"]); b.seek(destination["file_offset"])
                        self.assertEqual(a.read(item["nbytes"]), b.read(destination["nbytes"]))

    def test_guard_stops_uncovered_route_even_without_observation_or_capture_budget(self):
        self.pack()
        with GGUF(self.expanded) as model:
            _, start, end = model.metadata_value_ranges()["debugger.path.experts"]
        with self.expanded.open("r+b") as handle:
            handle.seek(start+8)
            self.assertEqual(handle.read(end-start-8), b"[[2]]")
            handle.seek(start+8); handle.write(b"[[0]]")
        rejected = self.root / "rejected.jsonl"
        result = self.run_native(self.expanded, rejected, "--require-path-guard", "--no-trace", "--max-events", "0", replay=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("path coverage missing expert 2 in block 0", result.stderr)
        events = [json.loads(line) for line in rejected.read_text().splitlines()]
        self.assertFalse(any(row["event"] == "token" for row in events))
        self.assertEqual(events[-1]["event"], "error")

    def test_incomplete_routes_and_overwrite_are_rejected(self):
        self.pack()
        with self.assertRaises(FileExistsError):
            export_path_model([self.reference], self.source, self.compact)
        rows = [json.loads(line) for line in self.reference.read_text().splitlines()]
        next(row for row in rows if row.get("event") == "tensor")["capture_partial"] = True
        self.reference.write_text("".join(json.dumps(row)+"\n" for row in rows))
        missing = self.root / "incomplete.gguf"
        with self.assertRaisesRegex(ValueError, "complete native I32"):
            export_path_model([self.reference], self.source, missing)
        self.assertFalse(missing.exists())

    def test_compact_model_is_not_silently_loaded_by_normal_runtime(self):
        self.pack()
        result = self.run_native(self.compact, self.root / "invalid.jsonl")
        self.assertNotEqual(result.returncode, 0)

    def test_direct_runtime_export_preserves_logits_without_a_compact_duplicate(self):
        report = export_path_model([self.reference], self.source, self.expanded, runtime_only=True)
        self.assertTrue(report["runtime_only"])
        result = self.run_native(self.expanded, self.root/"direct.jsonl", "--require-path-guard")
        self.assertEqual(result.returncode, 0, result.stderr)
        compared = compare_runs(self.reference, [self.root/"direct.jsonl"])
        self.assertTrue(all(row["candidates"][0]["max_abs"] == 0 for row in compared["rows"]))
        self.assertFalse(self.compact.exists())

    def test_compact_executes_without_original_or_expanded_model(self):
        export_path_model([self.reference], self.source, self.compact)
        candidate = self.root/"direct-compact.jsonl"
        result = self.run_native(self.compact, candidate, "--compact-path")
        self.assertEqual(result.returncode, 0, result.stderr)
        with candidate.open() as file: run = json.loads(next(file))
        self.assertTrue(run["compact_path_execution"])
        self.assertTrue(run["path_guard_enabled"])
        self.assertEqual(run["source_architecture"], "qwen2moe_path")
        with GGUF(self.compact) as model:
            self.assertEqual(run["model_parameter_bytes"], sum(t["nbytes"] for t in model.tensors()["items"]))
        self.assertFalse(self.expanded.exists())
        comparison = compare_captures(self.reference, candidate)
        self.assertEqual(comparison["different_tensors"], 0)
        self.assertTrue(all(row["candidates"][0]["max_abs"] == 0 for row in comparison["logits"]["rows"]))
        self.source.rename(self.root/"source-offline.gguf")
        independent = self.root/"compact-independent.jsonl"
        result = self.run_native(self.compact, independent, "--compact-path")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(str(independent)+".logits.bin").read_bytes(), Path(str(candidate)+".logits.bin").read_bytes())

    def test_compact_guard_blocks_missing_route_without_tracing(self):
        export_path_model([self.reference], self.source, self.compact)
        with GGUF(self.compact) as model: _, start, _ = model.metadata_value_ranges()["debugger.path.experts"]
        with self.compact.open("r+b") as file: file.seek(start+8); file.write(b"[[0]]")
        output = self.root/"uncovered-compact.jsonl"
        result = self.run_native(self.compact, output, "--compact-path", "--no-trace", "--max-events", "0", replay=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("path coverage missing expert 2 in block 0", result.stderr)
        self.assertFalse(any(json.loads(line)["event"] == "token" for line in output.read_text().splitlines()))

    def test_compact_maps_multiple_slots_and_different_blocks_without_renormalizing(self):
        source = write_tiny_moe(self.root/"two-blocks.gguf", True, True, experts_used=2, layers=2)
        ref = self.root/"two-reference.jsonl"
        filters = ["--filter", "l_out", "--filter", "ffn_moe_weights", "--filter", "ffn_moe_down"]
        result = self.run_native(source, ref, *filters)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = export_path_model([ref], source, self.compact)
        self.assertEqual(report["expert_ids"][0], [0, 2])
        self.assertNotEqual(report["expert_ids"][0], report["expert_ids"][1])
        output = self.root/"two-compact.jsonl"
        result = self.run_native(self.compact, output, "--compact-path", *filters)
        self.assertEqual(result.returncode, 0, result.stderr)
        comparison = compare_captures(ref, output)
        self.assertEqual(comparison["different_tensors"], 0)
        self.assertGreater(comparison["compared_tensors"], 20)
        self.assertTrue(all(row["candidates"][0]["max_abs"] == 0 for row in comparison["logits"]["rows"]))

    def test_compact_routing_reports_local_indices_original_ids_and_file_offsets(self):
        export_path_model([self.reference], self.source, self.compact)
        output = self.root/"compact-routing.jsonl"
        result = self.run_native(self.compact, output, "--compact-path", "--filter", "path_local_ids", "--filter", "ffn_moe_gate")
        self.assertEqual(result.returncode, 0, result.stderr)
        mapped = moe_routing(output, self.compact)
        self.assertEqual(len(mapped["items"]), 3)
        with GGUF(self.compact) as model: weight = model.tensor("blk.0.ffn_gate_exps.weight")
        for row in mapped["items"]:
            self.assertIsNone(row["omission_reason"])
            self.assertEqual(row["expert_id_space"], "compact_local")
            self.assertTrue(all(s["local_expert_id"] == 0 and s["original_expert_id"] == 2 for s in row["slots"]))
            self.assertTrue(all(s["file_offset"] == weight["file_offset"] for s in row["slots"]))

    def test_original_routing_audit_is_an_observation_control_with_identical_cpu_logits(self):
        output = self.root/"original-audited.jsonl"
        result = self.run_native(self.source, output, "--audit-routing")
        self.assertEqual(result.returncode, 0, result.stderr)
        with output.open() as file: run = json.loads(next(file))
        self.assertTrue(run["route_audit_enabled"])
        self.assertTrue(run["path_guard_enabled"])
        self.assertFalse(run["compact_path_execution"])
        comparison = compare_runs(self.reference, [output])
        self.assertTrue(all(row["candidates"][0]["max_abs"] == 0 for row in comparison["rows"]))

    def test_plan_counts_export_bytes_without_reading_weight_payloads(self):
        original_copy = GGUF.copy_bytes
        def only_metadata(model, handle, start, count):
            self.assertLessEqual(start+count, model.data_offset)
            return original_copy(model, handle, start, count)
        before = set(self.root.iterdir())
        with patch.object(GGUF, "copy_bytes", only_metadata):
            planned = plan_path_model([self.reference], self.source)
        self.assertEqual(set(self.root.iterdir()), before)
        self.assertFalse(planned["response_correctness_evaluated"])
        self.assertEqual(planned["blocks"][0]["selected_ids"], [2])
        exported = export_path_model([self.reference], self.source, self.compact)
        self.assertEqual(planned["planned_file_bytes"], exported["bytes"])
        self.assertEqual(planned["selected_expert_bytes"], exported["selected_expert_bytes"])
        with self.assertRaisesRegex(ValueError, "Duplicate traces"):
            plan_path_model([self.reference, self.reference], self.source)

    def test_incremental_plan_and_export_retain_initial_ids_and_add_required_experts(self):
        with GGUF(self.source) as model: embedding = model.tensor("token_embd.weight")
        with self.source.open("r+b") as file:
            file.seek(embedding["file_offset"]+4*32*4); file.write(struct.pack("<32f", -1, *([0]*31)))
        seed, extra = self.root/"seed.jsonl", self.root/"extra.jsonl"
        result = self.run_native(self.source, seed, "--save-tensor-data", replay=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        export_path_model([seed], self.source, self.compact)
        result = self.run_native(self.source, extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        planned = plan_path_model([extra], self.source, self.compact)
        self.assertEqual(planned["blocks"][0]["selected_ids"], [0, 2])
        self.assertEqual(planned["blocks"][0]["added_ids"], [0])
        self.assertEqual(planned["additional_expert_bytes"], 3*32*32*4)
        self.assertFalse(planned["steps"][0]["covered_by_initial"])
        output = self.root/"expanded-pool.gguf"
        exported = export_path_model([extra], self.source, output, initial=self.compact)
        self.assertEqual(planned["planned_file_bytes"], exported["bytes"])
        self.assertEqual(exported["expert_ids"], [[0, 2]])
        result = self.run_native(output, self.root/"new-result.jsonl", "--compact-path")
        self.assertEqual(result.returncode, 0, result.stderr)
        comparison = compare_runs(extra, [self.root/"new-result.jsonl"])
        self.assertTrue(all(row["candidates"][0]["max_abs"] == 0 for row in comparison["rows"]))

    def test_export_rejects_insufficient_disk_before_creating_a_partial_model(self):
        before = set(self.root.iterdir())
        with patch("gguf_debugger.path_model.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(OSError, "Not enough free space"):
                export_path_model([self.reference], self.source, self.compact)
        self.assertEqual(set(self.root.iterdir()), before)

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "Install optional MCP dependency")
    def test_mcp_exports_and_steps_through_its_guarded_runtime_artifact(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def exercise():
            params = StdioServerParameters(command=sys.executable,
                args=["-m", "gguf_debugger", "mcp", "--root", str(self.root),
                      "--work", str(self.root), "--native", str(Path(NATIVE).resolve())])
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as client:
                    await client.initialize()
                    async def call(name, arguments):
                        result = await client.call_tool(name, arguments)
                        self.assertFalse(result.isError, result.content)
                        return result.structuredContent or json.loads(next(c.text for c in result.content if c.type == "text"))
                    opened = await call("trace_open", {"file": self.reference.name})
                    plan = await call("path_model_plan", {"job_ids": [opened["job_id"]], "file": self.source.name, "limit": 1})
                    self.assertEqual(plan["total_blocks"], 1)
                    self.assertEqual(plan["blocks"][0]["selected_ids"], [2])
                    compared = await call("debug_compare_captures", {"reference_job_id": opened["job_id"],
                                          "candidate_job_id": opened["job_id"], "limit": 1})
                    self.assertEqual(compared["compared_tensors"], 3)
                    self.assertEqual(len(compared["tensor_rows"]), 1)
                    self.assertTrue(compared["has_more"])
                    packed = await call("path_model_export", {"job_ids": [opened["job_id"]],
                                        "file": self.source.name, "materialize": True})
                    self.assertEqual(plan["planned_file_bytes"], packed["bytes"])
                    started = await call("path_model_debug_start", {"file": packed["runtime"]["output"],
                                         "prompt": "Hello", "max_steps": 2, "ctx_size": 128})
                    job = started["job_id"]
                    async def wait(step):
                        for _ in range(200):
                            state = await call("job_status", {"job_id": job})
                            if state["state"] == "completed" or state["state"] == "paused" and state["debug"]["step"] == step:
                                return state
                            self.assertNotEqual(state["state"], "failed", state)
                            await asyncio.sleep(.01)
                        self.fail("Path model did not reach its expected token boundary")
                    await wait(0)
                    await call("debug_step", {"job_id": job, "expected_step": 0, "token_id": 3})
                    await wait(1)
                    await call("debug_step", {"job_id": job, "expected_step": 1, "token_id": 4})
                    state = await wait(2)
                    for _ in range(200):
                        state = await call("job_status", {"job_id": job})
                        if state["state"] == "completed":
                            break
                        await asyncio.sleep(.01)
                    self.assertEqual(state["state"], "completed")
                    events = [json.loads(line) for line in Path(state["trace_path"]).read_text().splitlines()]
                    self.assertTrue(events[0]["path_guard_enabled"])
                    self.assertEqual(events[-1]["path_guard_checks"], 3)
                    compact = await call("path_model_debug_start", {"file": packed["output"],
                        "prompt": "Hello", "max_steps": 1, "ctx_size": 128,
                        "filters": ["ffn_moe", "path_local_ids"]})
                    job = compact["job_id"]
                    await wait(0)
                    routed = await call("moe_routing", {"file": packed["output"], "job_id": job})
                    self.assertTrue(routed["items"])
                    self.assertTrue(all(row["omission_reason"] is None and row["expert_id_space"] == "compact_local" for row in routed["items"]))
                    await call("debug_step", {"job_id": job, "expected_step": 0, "token_id": 3})
                    state = await wait(1)
                    for _ in range(200):
                        state = await call("job_status", {"job_id": job})
                        if state["state"] == "completed": break
                        await asyncio.sleep(.01)
                    self.assertEqual(state["state"], "completed")
                    with Path(state["trace_path"]).open() as file: run = json.loads(next(file))
                    self.assertTrue(run["compact_path_execution"])
        asyncio.run(exercise())
