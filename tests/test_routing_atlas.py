"""Router margins, cross-trace changes, expert coverage and capture budgets."""
import asyncio
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest

from fixture_gguf import STRING, UINT32, Tensor, make_gguf, write_tiny_moe
from gguf_debugger.routing_atlas import (capture_budget, routing_compare, routing_coverage,
                                         routing_summary)

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")
PROJECT = Path(__file__).resolve().parents[1]


def softmax32(values):
    peak = max(values)
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps)
    return [struct.unpack("<f", struct.pack("<f", e / total))[0] for e in exps]


class TraceWriter:
    """Writes the native collector's JSONL and adjacent .data.bin layout."""

    def __init__(self, path, prompt=(10, 11, 12), replay=(), **run):
        self.path = Path(path)
        self.sidecar = Path(str(self.path) + ".data.bin")
        self.data = bytearray()
        self.events = []
        self.run = {"event": "run", "run_id": "run-1", "tensor_data_byte_order": "little",
                    "prompt_token_ids": list(prompt), "replay_token_ids": list(replay),
                    "data_file": self.sidecar.name, "source_file": "/models/a.gguf",
                    "backend_selection": "CPU", **run}

    def tensor(self, name, dtype, shape, values, epoch, start, end, phase="prefill", partial=False):
        raw = struct.pack("<" + {"f32": "f", "i32": "i"}[dtype] * len(values), *values)
        self.events.append({
            "event": "tensor", "run_id": self.run["run_id"], "name": name, "dtype": dtype,
            "shape": list(shape), "graph_epoch": epoch, "layer": int(name.rsplit("-", 1)[1]),
            "phase": phase, "token_position_start": start, "token_position_end_exclusive": end,
            "capture_layout": "ggml_logical_axis_0_fastest", "capture_partial": partial,
            "data_file": self.sidecar.name, "data_offset_bytes": len(self.data),
            "captured_bytes": len(raw), "total_tensor_bytes": len(raw) * (2 if partial else 1)})
        self.data += raw

    def router(self, layer, epoch, start, end, logits, selected, phase="prefill", probs=True,
               weights=True, partial_topk=False):
        experts, rows, k = len(logits[0]), len(logits), len(selected[0])
        prob_rows = [softmax32(row) for row in logits]
        self.tensor(f"ffn_moe_logits-{layer}", "f32", [experts, rows, 1, 1],
                    [v for row in logits for v in row], epoch, start, end, phase)
        if probs:
            self.tensor(f"ffn_moe_probs-{layer}", "f32", [experts, rows, 1, 1],
                        [v for row in prob_rows for v in row], epoch, start, end, phase)
        self.tensor(f"ffn_moe_topk-{layer}", "i32", [k, rows, 1, 1],
                    [e for row in selected for e in row], epoch, start, end, phase, partial_topk)
        if weights:
            self.tensor(f"ffn_moe_weights-{layer}", "f32", [1, k, rows, 1],
                        [prob_rows[r][e] for r, row in enumerate(selected) for e in row],
                        epoch, start, end, phase)

    def token(self, position, token_id, piece):
        self.events.append({"event": "token", "phase": "generation", "position": position,
                            "token_id": token_id, "piece": piece})

    def write(self):
        self.path.write_text("".join(json.dumps(e) + "\n" for e in [self.run, *self.events]))
        self.sidecar.write_bytes(bytes(self.data))
        return self.path


def standard_trace(path, generated=99):
    trace = TraceWriter(path, replay=(13,))
    trace.router(0, 1, 0, 3, [[2.0, 1.5, 1.0, 0.25], [0.0, 1.0, 0.0, 3.0], [1.0, 1.0, 1.0, 0.0]],
                 [[0, 1], [3, 1], [0, 1]])
    trace.router(1, 1, 0, 3, [[0.5, 0.25, 2.0, 0.0]], [[2, 0]])
    trace.router(0, 2, 3, 4, [[0.0, 0.0, 0.5, 0.75]], [[3, 2]], phase="decode")
    trace.token(4, generated, "x")
    trace.router(0, 3, 4, 5, [[1.0, 0.0, 0.0, 0.0]], [[0, 1]], phase="decode")
    return trace.write()


class RoutingSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_complete_strided_topk_preserves_every_logical_row_and_coverage(self):
        trace = TraceWriter(self.root / "strided.jsonl")
        trace.tensor("ffn_moe_topk-0", "i32", [2, 3, 1, 1],
                     [0, 1, 2, 3, 1, 3], 1, 0, 3)
        trace.events[-1]["total_tensor_bytes"] = 72
        trace.events[-1]["strides_bytes"] = [4, 32, 96, 96]
        path = trace.write()
        result = routing_summary(path)
        self.assertEqual(result["rows_total"], 3)
        self.assertEqual(result["omissions"], {})
        self.assertEqual([r["experts"] for r in result["items"]], [[0, 1], [2, 3], [1, 3]])
        self.assertEqual(routing_coverage([path], expert_count=4)["distinct_slots"], 4)
        self.assertEqual(routing_compare(path, path)["rows"]["aligned"], 3)

    def test_strided_partial_and_wrong_logical_size_still_rejected(self):
        for partial, captured, expected in ((True, 24, "partial_or_unsaved_capture"),
                                             (False, 20, "byte_count_mismatch")):
            trace = TraceWriter(self.root / "invalid.jsonl")
            trace.tensor("ffn_moe_topk-0", "i32", [2, 3, 1, 1],
                         [0, 1, 2, 3, 1, 3], 1, 0, 3, partial=partial)
            trace.events[-1].update(total_tensor_bytes=72, captured_bytes=captured)
            result = routing_summary(trace.write())
            self.assertEqual(result["rows_total"], 0)
            self.assertEqual(result["omissions"], {expected: 1})

    def test_margins_positions_tokens_and_consistency(self):
        result = routing_summary(standard_trace(self.root / "a.jsonl"), limit=200, sort="layer")
        self.assertEqual(result["rows_total"], 6)
        self.assertEqual(result["status_counts"], {"ok": 6})
        self.assertEqual(result["rows_below_logit_margin"],
                         {"0.01": 2, "0.05": 2, "0.1": 2, "0.25": 2, "0.5": 3, "1": 5})
        self.assertEqual((result["inconsistent_rows"], result["weight_mismatch_rows"]), (0, 0))
        rows = {(r["layer"], r["position"]): r for r in result["items"]}
        first = rows[(0, 0)]
        self.assertEqual((first["experts"], first["logit_margin"], first["runner_up"], first["order_gap"]),
                         ([0, 1], 0.5, 2, 0.5))
        self.assertTrue(first["consistent_with_scores"] and first["weights_match_probabilities"])
        self.assertEqual(rows[(0, 1)]["runner_up"], 0)  # Ties break toward the lower expert ID.
        self.assertEqual(rows[(0, 2)]["logit_margin"], 0.0)  # A tie is still consistent.
        output = rows[(1, 2)]
        self.assertTrue(output["position_inferred"])
        self.assertEqual((output["token_id"], output["logit_margin"]), (12, 0.25))
        self.assertEqual(rows[(0, 3)]["token_id"], 13)  # Replay token.
        self.assertEqual((rows[(0, 4)]["token_id"], rows[(0, 4)]["piece"]), (99, "x"))
        mass = rows[(0, 0)]["selected_mass"]
        self.assertAlmostEqual(mass, sum(first["weights"]), places=6)
        self.assertGreater(first["entropy_nats"], 0)
        self.assertEqual(result["layers"][0]["rows"], 5)
        self.assertNotIn("_scores", first)

    def test_sort_by_margin_and_paging(self):
        result = routing_summary(standard_trace(self.root / "a.jsonl"), sort="margin", limit=2)
        self.assertEqual([r["logit_margin"] for r in result["items"]], [0.0, 0.0])
        self.assertTrue(result["has_more"])
        rest = routing_summary(self.root / "a.jsonl", sort="margin", offset=2, limit=10)
        self.assertEqual([r["logit_margin"] for r in rest["items"]], [0.25, 0.5, 0.5, 1.0])

    def test_inconsistent_nonfinite_partial_and_derived_rows(self):
        trace = TraceWriter(self.root / "b.jsonl")
        trace.router(0, 1, 0, 1, [[2.0, 1.0, 3.0, 0.0]], [[0, 1]])
        trace.router(1, 1, 0, 1, [[float("nan"), 1.0, 0.0, 0.0]], [[1, 2]])
        trace.router(2, 1, 0, 1, [[0.0, 2.0, 1.0, 0.0]], [[1, 2]], partial_topk=True)
        trace.router(3, 1, 0, 1, [[0.0, 2.0, 1.0, 0.0]], [[1, 2]], probs=False, weights=False)
        result = routing_summary(trace.write(), limit=10, sort="layer")
        rows = {r["layer"]: r for r in result["items"]}
        self.assertEqual((rows[0]["logit_margin"], rows[0]["consistent_with_scores"]), (-2.0, False))
        self.assertEqual(result["inconsistent_rows"], 1)
        self.assertEqual(rows[1]["status"], "nonfinite")
        self.assertEqual(rows[2]["selection_source"], "derived_from_scores")
        self.assertEqual(rows[2]["experts"], [1, 2])
        self.assertEqual(result["omissions"], {"partial_or_unsaved_capture": 1})
        self.assertEqual((rows[3]["probabilities"], rows[3]["logit_margin"]), ("derived_float64", 1.0))
        self.assertIsNone(rows[3]["weights_match_probabilities"])

    def test_rejects_invalid_requests(self):
        path = standard_trace(self.root / "a.jsonl")
        for arguments in ({"limit": 0}, {"limit": 201}, {"offset": -1}, {"sort": "x"},
                          {"margin_thresholds": [0]}, {"margin_thresholds": ["a"]},
                          {"margin_thresholds": []}, {"layers": [-1]}, {"layers": [True]}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                routing_summary(path, **arguments)
        other = self.root / "not-a-trace.jsonl"
        other.write_text(json.dumps({"event": "tensor"}) + "\n")
        with self.assertRaises(ValueError):
            routing_summary(other)


class RoutingCompareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def pair(self, second_token=50):
        first = TraceWriter(self.root / "a.jsonl")
        first.router(0, 1, 0, 3, [[2.0, 1.5, 1.0, 0.25], [1.0, 0.75, 0.7421875, 0.0], [3.0, 2.0, 0.0, 0.0]],
                     [[0, 1], [0, 1], [0, 1]])
        first.token(3, 50, "a")
        first.router(0, 2, 3, 4, [[1.0, 0.5, 0.0, 0.0]], [[0, 1]], phase="decode")
        second = TraceWriter(self.root / "b.jsonl", backend_selection="MTL0")
        second.router(0, 1, 0, 3, [[2.0, 1.5, 1.0, 0.25], [1.0, 0.7421875, 0.75, 0.0], [3.0, 2.0, 0.0, 0.0]],
                      [[0, 1], [0, 2], [1, 0]])
        second.token(3, second_token, "b")
        second.router(0, 2, 3, 4, [[1.0, 0.5, 0.0, 0.0]], [[0, 1]], phase="decode")
        return first.write(), second.write()

    def test_set_changes_are_binned_by_reference_margin(self):
        result = routing_compare(*self.pair(second_token=50))
        self.assertEqual(result["categories"], {"same_set_same_order": 2, "different_set": 1,
                                                "same_set_other_order": 1})
        bins = {b["logit_margin"]: b for b in result["flip_rate_by_reference_margin"]}
        self.assertEqual((bins["[0, 0.01)"]["rows"], bins["[0, 0.01)"]["different_set"]), (1, 1))
        self.assertEqual(result["reference_margin_at_set_changes"]["max"], 0.0078125)
        self.assertEqual(result["set_changes_with_drift_at_least_margin"], 1)
        change = next(item for item in result["items"] if item["change"] == "different_set")
        self.assertEqual((change["only_a"], change["only_b"], change["logit_drift"]), ([1], [2], 0.0078125))
        self.assertEqual(result["changed_rows"], 2)
        self.assertIsNone(result["token_alignment"]["first_divergence"])

    def test_rows_after_the_first_differing_token_are_excluded(self):
        result = routing_compare(*self.pair(second_token=51))
        self.assertEqual(result["token_alignment"]["first_divergence"], 3)
        self.assertEqual(result["rows"]["excluded_after_token_divergence"], 1)
        self.assertEqual(result["rows"]["aligned"], 3)


class RoutingCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def trace(self, name, selected, prompt=(10, 11, 12)):
        writer = TraceWriter(self.root / name, prompt=prompt)
        logits = [0.0, 0.0, 0.0, 0.0]
        for rank, expert in enumerate(selected):
            logits[expert] = 2.0 - rank
        writer.router(0, 1, 0, 1, [logits], [list(selected)])
        return writer.write()

    def test_growth_curve_permutations_and_unused_experts(self):
        paths = [self.trace("a.jsonl", (0, 1)), self.trace("b.jsonl", (0, 2), prompt=(9,)),
                 self.trace("c.jsonl", (0, 1))]
        result = routing_coverage(paths, permutations=8, seed=3)
        self.assertEqual([p["slots_in_given_order"] for p in result["growth_curve"]], [2, 3, 3])
        self.assertEqual((result["distinct_slots"], result["total_slots_in_observed_layers"]), (3, 4))
        self.assertEqual(result["fraction_used"], 0.75)
        self.assertEqual(result["distinct_token_sequences"], 2)
        layer = result["layers"][0]
        self.assertEqual(layer["unused_experts"], [3])
        self.assertEqual((layer["most_selected"][0]["expert"], layer["most_selected"][0]["share"]), (0, 0.5))
        self.assertEqual(result["new_slots_in_last_traces"]["given_order"], 0)
        self.assertEqual(routing_coverage(paths, permutations=8, seed=3), result)

    def test_expert_count_fills_in_when_scores_are_absent(self):
        writer = TraceWriter(self.root / "ids.jsonl")
        writer.tensor("ffn_moe_topk-0", "i32", [2, 1, 1, 1], [1, 3], 1, 0, 1)
        path = writer.write()
        without = routing_coverage([path], permutations=0)
        self.assertIsNone(without["total_slots_in_observed_layers"])
        with_count = routing_coverage([path], permutations=0, expert_count=4)
        self.assertEqual(with_count["layers"][0]["unused_experts"], [0, 2])

    def test_rejects_invalid_requests(self):
        path = self.trace("a.jsonl", (0, 1))
        for arguments in ({"paths": []}, {"paths": [path], "permutations": 257},
                          {"paths": [path], "top_experts": 0}, {"paths": [path], "seed": -1},
                          {"paths": [path], "expert_count": 0}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                routing_coverage(**arguments)


class CaptureBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_budget_uses_model_dimensions_and_flags_partial_events(self):
        model = write_tiny_moe(self.root / "moe.gguf", experts_used=2, layers=2)
        result = capture_budget(model, ["ffn_out", "ffn_moe_down", "ffn_moe_logits", "ffn_moe_topk",
                                        "kq_soft_max"], tokens=10, n_kv=16, max_tensor_bytes=2000)
        sites = {row["site"]: row for row in result["sites"]}
        self.assertEqual({name: row["bytes_per_token_and_block"] for name, row in sites.items()},
                         {"ffn_out": 128, "ffn_moe_down": 256, "ffn_moe_logits": 12, "ffn_moe_topk": 8,
                          "kq_soft_max": 256})
        self.assertEqual(sites["kq_soft_max"]["bytes_per_event"], 2560)
        self.assertTrue(sites["kq_soft_max"]["event_exceeds_max_tensor_bytes"])
        self.assertEqual(result["bytes_total"], (128 + 256 + 12 + 8 + 256) * 10 * 2)
        half = capture_budget(model, ["ffn_out", "ffn_moe_topk"], tokens=1, dtype="f16")
        self.assertEqual([row["bytes_per_token_and_block"] for row in half["sites"]], [64, 8])

    def test_qwen_dimensions_match_the_documented_budget(self):
        metadata = [("general.architecture", STRING, "qwen2moe"), ("general.alignment", UINT32, 32)]
        metadata += [(f"qwen2moe.{key}", UINT32, value) for key, value in (
            ("embedding_length", 2048), ("block_count", 24), ("attention.head_count", 16),
            ("expert_count", 60), ("expert_used_count", 4), ("expert_feed_forward_length", 1408),
            ("expert_shared_feed_forward_length", 5632))]
        model = make_gguf([Tensor("dense.weight", (1,), 0, struct.pack("<f", 0.0))], metadata) \
            .write(self.root / "qwen-dims.gguf")
        half = capture_budget(model, ["ffn_out", "ffn_moe_down", "ffn_moe_swiglu"], tokens=1, blocks=[23], dtype="f16")
        self.assertEqual([row["bytes_per_token_and_block"] for row in half["sites"]], [4096, 16384, 11264])
        attention = capture_budget(model, ["kq_soft_max"], tokens=256, n_kv=256)
        self.assertEqual(attention["sites"][0]["bytes_per_event"], 4 * 1024 * 1024)
        self.assertEqual(attention["bytes_total"], 96 * 1024 * 1024)

    def test_rejects_unknown_sites_and_blocks(self):
        model = write_tiny_moe(self.root / "moe.gguf")
        for arguments in ({"sites": ["unknown"], "tokens": 1}, {"sites": ["ffn_out"], "tokens": 0},
                          {"sites": ["ffn_out"], "tokens": 1, "blocks": [5]},
                          {"sites": ["ffn_out"], "tokens": 1, "dtype": "q8"}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                capture_budget(model, **arguments)


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE for actual router captures")
class NativeRoutingTests(unittest.TestCase):
    def test_cpu_and_metal_router_rows_are_consistent_and_comparable(self):
        from gguf_debugger.jobs import TraceJobs
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        model = write_tiny_moe(root / "moe.gguf", nonzero_ffn=True, experts_used=2, layers=2, vary_embeddings=True)
        jobs = TraceJobs(str(Path(NATIVE).resolve()), root / "work")
        self.addCleanup(jobs.close)
        traces = []
        for gpu in (0, 99):
            job = jobs.start(model, "Hello world", n_predict=2, ctx_size=128, gpu_layers=gpu, threads=2,
                             filters=["ffn_moe_logits", "ffn_moe_probs", "ffn_moe_topk", "ffn_moe_weights"],
                             save_tensor_data=True, max_events=256, max_tensor_bytes=65536,
                             max_total_bytes=4 * 1024 * 1024)["job_id"]
            for _ in range(2000):
                status = jobs.status(job)
                if status["state"] not in ("running", "paused"):
                    break
                time.sleep(.01)
            self.assertEqual(status["state"], "completed", status)
            traces.append(Path(status["trace_path"]))
        for trace in traces:
            summary = routing_summary(trace, limit=200)
            self.assertGreater(summary["rows_total"], 0)
            self.assertEqual(summary["status_counts"], {"ok": summary["rows_total"]})
            self.assertEqual(summary["inconsistent_rows"], 0, summary)
            first_block = [row for row in summary["items"] if row["layer"] == 0]
            self.assertTrue(first_block)
            for row in first_block:  # The fixture's first router prefers expert 2, then expert 0.
                self.assertEqual(row["experts"], [2, 0])
                self.assertGreater(row["logit_margin"], 0)
        comparison = routing_compare(*traces)
        self.assertGreater(comparison["rows"]["aligned"], 0)
        self.assertEqual(sum(comparison["categories"].values()), comparison["rows"]["aligned"])
        coverage = routing_coverage(traces, permutations=4)
        self.assertLessEqual(coverage["distinct_slots"], 6)
        self.assertEqual(coverage["total_slots_in_observed_layers"], 6)


def process_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


@unittest.skipUnless(importlib.util.find_spec("mcp") is not None, "Optional MCP SDK is not installed")
class RoutingMCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root, self.work = base / "models", base / "work"
        self.root.mkdir()
        self.work.mkdir()
        write_tiny_moe(self.root / "moe.gguf", experts_used=2, layers=2)
        standard_trace(self.work / "routes.jsonl")

    async def test_tools_are_listed_and_read_saved_traces(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        def payload(result):
            self.assertFalse(result.isError, result)
            data = getattr(result, "structuredContent", None)
            return data if data is not None else json.loads(
                next(item.text for item in result.content if item.type == "text"))

        async def check(session):
            names = {tool.name for tool in (await session.list_tools()).tools}
            self.assertTrue({"routing_summary", "routing_compare", "routing_coverage", "capture_budget"} <= names)
            handle = payload(await session.call_tool("trace_open", {"file": "routes.jsonl"}))["job_id"]
            summary = payload(await session.call_tool("routing_summary", {"job_id": handle, "sort": "margin"}))
            self.assertEqual(summary["rows_total"], 6)
            compared = payload(await session.call_tool("routing_compare", {"job_id": handle, "other_job_id": handle}))
            self.assertEqual(compared["categories"], {"same_set_same_order": 6})
            coverage = payload(await session.call_tool("routing_coverage", {"job_ids": [handle], "permutations": 2}))
            self.assertEqual(coverage["distinct_slots"], 6)  # Block 0 uses all four experts, block 1 two.
            budget = payload(await session.call_tool("capture_budget", {
                "file": "moe.gguf", "sites": ["ffn_moe_logits"], "tokens": 4}))
            self.assertEqual(budget["sites"][0]["bytes_per_token_and_block"], 12)
            failed = await session.call_tool("routing_summary", {"job_id": handle, "limit": 0})
            self.assertTrue(failed.isError)

        params = StdioServerParameters(command=sys.executable, env=process_env(),
                                       args=["-m", "gguf_debugger", "mcp", "--root", str(self.root),
                                             "--work", str(self.work)])
        async def session_run():
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    await check(session)
        await asyncio.wait_for(session_run(), timeout=60)


if __name__ == "__main__":
    unittest.main()
