"""Quantized live collector coverage, using the preserved binaries on real backends."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from fixture_gguf import write_quantized_live_moe
from experiments.q8_k_reference import audit_row, encode_q8_k
from gguf_debugger.jobs import TraceJobs, native_command
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import iter_events

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE for quantized live CPU/Metal checks")
class QuantizedLiveGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.native = Path(NATIVE).resolve()
        self.model = write_quantized_live_moe(self.root / "q3.gguf")
        self.model_sha = hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.jobs = TraceJobs(str(self.native), self.root / "jobs")
        self.addCleanup(self.jobs.close)

    def wait(self, job, predicate):
        deadline = time.monotonic()+20
        while time.monotonic() < deadline:
            state = self.jobs.status(job)
            if predicate(state):
                return state
            self.assertIn(state["state"], ("running", "paused"), state)
            time.sleep(.005)
        self.fail("Quantized live worker did not reach the expected state")

    def node(self, job, step=0, after=-1):
        return self.wait(job, lambda state: state["state"] == "paused"
                         and state["debug"].get("pause_kind") == "node"
                         and state["debug"]["step"] == step
                         and state["debug"]["pause_id"] > after)["debug"]

    def start(self, gpu, **options):
        args = dict(interactive=True, breakpoints=["ffn_moe_gate-0"], n_predict=0,
                    ctx_size=128, gpu_layers=gpu, filters=["ffn_moe_topk-"], save_tensor_data=True,
                    save_logits=True, audit_routing=True, route_guard_mode="post_router_live",
                    max_events=128, max_total_bytes=1024**2, max_tensor_bytes=65536)
        args.update(options)
        job = self.jobs.start(self.model, "Hello", **args)["job_id"]
        return job, self.node(job)

    def view(self, job, node, **options):
        args = dict(expected_pause=node["pause_id"], expert_id=2, row_start=2,
                    row_count=2, column_start=64, column_count=128)
        args.update(options)
        return self.jobs.weight_view(job, **args)

    def finish(self, job, ready):
        self.jobs.node_command(job, ready["pause_id"], until_token=True)
        state = self.wait(job, lambda state: state["state"] not in ("running", "paused"))
        self.assertEqual(state["state"], "completed", state)
        logits = Path(str(state["trace_path"])+".logits.bin").read_bytes()
        self.assertTrue(logits)
        self.assertTrue(all(math.isfinite(x) for x in struct.unpack(f"<{len(logits)//4}f", logits)))
        return Path(state["trace_path"])

    def saved(self, job, storage):
        path = Path(str(self.jobs.trace_path(job))+".data.bin")
        self.assertEqual(storage["data_file"], path.name)
        with path.open("rb") as file:
            file.seek(storage["offset_bytes"])
            result = file.read(storage["bytes"])
        self.assertEqual(len(result), storage["bytes"])
        return result

    def test_q3_live_tiles_and_independent_cpu_dots_preserve_all_decode_logits(self):
        for gpu in (0, 99):
            with self.subTest(gpu=gpu):
                control = self.root / f"ordinary-{gpu}.jsonl"
                command = native_command(str(self.native), self.model, "Hello", control, n_predict=0,
                    ctx_size=128, gpu_layers=gpu, no_trace=True, replay_token_ids=[3, 4])
                process = subprocess.run([*command, "--save-logits"], text=True, capture_output=True, timeout=30)
                self.assertEqual(process.returncode, 0, process.stderr)
                job, node = self.start(gpu, n_predict=2)
                pid = self.jobs.jobs[job]["process"].pid
                with GGUF(self.model) as header:
                    tensor = header.tensor("blk.0.ffn_gate_exps.weight")
                for step in range(3):
                    if step:
                        node = self.node(job, step)
                    result = self.view(job, node)
                    view = result["weight_view"]
                    self.assertEqual(view["weight_type"], "q3_K")
                    self.assertEqual(view["output_buffer_backend"], "CPU" if gpu == 0 else "MTL0")
                    self.assertEqual(view["routing_original_ids"], [2, 0])
                    self.assertLessEqual(view["budget_bytes_used"], 65536)
                    self.assertEqual(self.jobs.jobs[job]["process"].pid, pid)
                    raw_input = self.saved(job, view["input_storage"])
                    self.assertEqual(len(raw_input), 1024)
                    if gpu == 0:
                        encoded = self.saved(job, view["cpu_reference"]["encoded_input_storage"])
                        self.assertEqual(encode_q8_k(raw_input), encoded)
                        self.assertEqual(len(encoded), 292)
                    else:
                        self.assertEqual(view["cpu_reference"]["status"], "not_applicable_backend")
                    for row in view["rows"]:
                        raw = self.saved(job, row["weight_storage"])
                        self.assertEqual(len(raw), 110)
                        offset = tensor["file_offset"]+(2*32+row["output_channel"])*110
                        with self.model.open("rb") as file:
                            file.seek(offset)
                            self.assertEqual(file.read(110), raw)
                        delta = (1+(2+row["output_channel"]) % 4)/1024
                        self.assertEqual(row["weights"], [delta*2]*128)
                        if gpu == 0:
                            reference = audit_row(raw, raw_input, encoded, row, row["observed_output"])
                            self.assertEqual(reference["residual"], 0)
                    cached = self.view(job, node)
                    self.assertTrue(cached["cache_hit"])
                    self.assertEqual(cached["weight_view"], view)
                    self.jobs.node_command(job, result["pause_id"], until_token=True)
                    if step < 2:
                        self.wait(job, lambda state: state["state"] == "paused"
                                  and state["debug"].get("pause_kind") == "token"
                                  and state["debug"]["step"] == step)
                        self.jobs.step(job, step, token_id=[3, 4][step])
                state = self.wait(job, lambda state: state["state"] not in ("running", "paused"))
                self.assertEqual(state["state"], "completed", state)
                actual = Path(str(state["trace_path"])+".logits.bin").read_bytes()
                expected = Path(str(control)+".logits.bin").read_bytes()
                self.assertEqual(len(actual), len(expected))
                self.assertEqual(len(actual), 3*260*4)
                a, b = (struct.unpack("<780f", raw) for raw in (actual, expected))
                self.assertTrue(all(math.isfinite(x) for vector in (a, b) for x in vector))
                self.assertTrue(any(x != 0 for x in a))
                for start in range(0, 780, 260):
                    left, right = a[start:start+260], b[start:start+260]
                    self.assertLessEqual(max(abs(x-y) for x, y in zip(left, right)), 1e-5)
                    self.assertEqual(max(range(260), key=left.__getitem__), max(range(260), key=right.__getitem__))
                events = list(iter_events(state["trace_path"]))
                self.assertEqual(sum(e["event"] == "debug_weight_view" for e in events), 3)
                self.assertEqual(events[-1]["path_guard_checks"], 3)
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(), self.model_sha)

    def test_not_routed_returns_no_row_operands_and_next_request_recovers(self):
        for gpu in (0, 99):
            with self.subTest(gpu=gpu):
                job, node = self.start(gpu)
                result = self.view(job, node, expert_id=1)
                self.assertEqual(result["weight_view"]["status"], "not_routed")
                self.assertNotIn("rows", result["weight_view"])
                self.assertNotIn("input_storage", result["weight_view"])
                recovered = self.view(job, self.node(job, after=node["pause_id"]))
                self.assertEqual(recovered["weight_view"]["status"], "observed")
                self.finish(job, recovered)

    def test_remaining_and_per_tensor_budgets_reject_before_operand_reads(self):
        for gpu in (0, 99):
            for limit in ({"max_total_bytes": 64}, {"max_tensor_bytes": 1024}):
                with self.subTest(gpu=gpu, limit=limit):
                    job, node = self.start(gpu, **limit)
                    with self.assertRaisesRegex(ValueError, "budget"):
                        self.view(job, node)
                    rejected = self.node(job, after=node["pause_id"])
                    self.assertEqual(rejected["captured_bytes"], node["captured_bytes"])
                    self.assertFalse(any(e["event"] == "debug_weight_view" for e in iter_events(self.jobs.trace_path(job))))
                    self.finish(job, rejected)

    def test_stale_pause_epoch_and_tensor_are_all_rejected_on_cpu_and_metal(self):
        for gpu in (0, 99):
            with self.subTest(gpu=gpu):
                job, node = self.start(gpu)
                for field in ("expected_pause", "expected_epoch", "expected_tensor_id"):
                    packet = {"expected_pause": node["pause_id"], "expected_epoch": node["graph_epoch"],
                              "expected_tensor_id": node["tensor_id"], "row_start": 2, "row_count": 2,
                              "column_start": 64, "column_count": 128}
                    packet[field] += 1
                    process = self.jobs.jobs[job]["process"]
                    process.stdin.write(("inspect_weights "+json.dumps(packet)+"\n").encode())
                    process.stdin.flush()
                    rejected = self.node(job, after=node["pause_id"])
                    self.assertIn("stale", rejected["weight_view_error"])
                    self.assertEqual(rejected["captured_bytes"], node["captured_bytes"])
                    node = rejected
                self.assertFalse(any(e["event"] == "debug_weight_view" for e in iter_events(self.jobs.trace_path(job))))
                self.finish(job, self.view(job, node))

    def test_quantized_live_reads_and_guard_survive_capture_cap_on_both_backends(self):
        for gpu in (0, 99):
            with self.subTest(gpu=gpu):
                job, node = self.start(gpu, max_events=1)
                self.assertTrue(node["event_cap_reached"])
                trace = self.finish(job, self.view(job, node))
                summary = list(iter_events(trace))[-1]
                self.assertEqual(summary["tensor_events"], 1)
                self.assertEqual(summary["path_guard_checks"], 1)
                self.assertEqual(summary["expert_nodes_authorized"], 3)

    def test_live_cpu_repack_reads_canonical_rows_and_preserves_budget(self):
        self.model = write_quantized_live_moe(self.root / "q4.gguf", kind="q4_0")
        digest = hashlib.sha256(self.model.read_bytes()).hexdigest()
        job, node = self.start(0)
        result = self.view(job, node)
        view = result["weight_view"]
        self.assertEqual(view["weight_buffer_backend"], "CPU_REPACK")
        self.assertEqual(view["weight_read_source"], "canonical_gguf_for_repacked_buffer")
        self.assertEqual(view["canonical_payload_bytes_read"], 2*8*18)
        self.assertGreater(view["canonical_header_bytes_read"], 0)
        self.assertEqual(view["budget_bytes_used"], view["backend_bytes_read"]
                         + view["canonical_payload_bytes_read"]+view["derived_operand_bytes"])
        with GGUF(self.model) as header:
            tensor = header.tensor(view["weight_name"])
        for row in view["rows"]:
            raw = self.saved(job, row["weight_storage"])
            offset = tensor["file_offset"]+(2*32+row["output_channel"])*144
            with self.model.open("rb") as file:
                file.seek(offset)
                self.assertEqual(file.read(144), raw)
            self.assertEqual(row["weights"], [2*(1+(2+row["output_channel"]) % 4)/1024]*128)
        self.finish(job, result)
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(), digest)

    def test_dense_shared_ffn_is_rejected_as_live_route_guard_breakpoint(self):
        with patch("gguf_debugger.jobs.subprocess.Popen") as popen:
            with self.assertRaisesRegex(ValueError, "exact"):
                self.start(0, breakpoints=["ffn_gate_shexp-0"])
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
