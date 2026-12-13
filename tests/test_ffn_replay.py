"""Native numerical checks on a connected, untrained FFN fixture."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from fixture_gguf import write_tiny_moe
from gguf_debugger.ffn_bundle import write_ffn_bundle
from gguf_debugger.ffn_replay import replay_ffn_bundle
from gguf_debugger.reader import GGUF

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE and Path(NATIVE).with_name("gguf-ffn-replay").is_file(),
                     "Build gguf-ffn-replay and set GGUF_DEBUG_NATIVE")
class ConnectedFFNTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = write_tiny_moe(self.root / "untrained.gguf", nonzero_ffn=True)
        self.trace = self.root / "trace.jsonl"
        result = subprocess.run([NATIVE, "--model", str(self.model), "--output", str(self.trace),
                                 "--gpu-layers", "0", "--replay-token", "3", "--filter", "ffn_",
                                 "--save-tensor-data", "--max-tensor-bytes", "65536"],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.bundle = self.root / "block.gguf"

    def run_replay(self, *args):
        return subprocess.run([str(Path(NATIVE).with_name("gguf-ffn-replay")), str(self.bundle), "CPU", *args],
                              capture_output=True, text=True, timeout=30)

    def test_computes_all_stages_independently_of_the_original_file_and_references(self):
        report = write_ffn_bundle(self.trace, self.model, self.bundle, 2, 0)
        self.assertEqual(report["external_activation_inputs"], ["ffn_inp"])
        self.model.rename(self.root / "original-offline.gguf")
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        baseline = json.loads(result.stdout)
        self.assertTrue(baseline["router_recomputed"])
        self.assertTrue(baseline["same_route"])
        self.assertEqual(len(baseline["stages"]), 18)
        self.assertEqual(max(stage["max_abs"] for stage in baseline["stages"]), 0)
        self.assertTrue(any(v != 0 for v in baseline["output_samples"]))
        with GGUF(self.bundle) as bundle:
            ref = bundle.tensor("ref.ffn_norm")
        with self.bundle.open("r+b") as handle:
            handle.seek(ref["file_offset"])
            handle.write(struct.pack("<f", 1000) * (ref["nbytes"] // 4))
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        poisoned = json.loads(result.stdout)
        self.assertGreater(poisoned["stages"][0]["max_abs"], 990)
        self.assertEqual(poisoned["output_samples"], baseline["output_samples"])
        self.assertEqual(poisoned["stages"][1:], baseline["stages"][1:])
        result = self.run_replay("0")
        self.assertEqual(result.returncode, 0, result.stderr)
        edited = json.loads(result.stdout)
        self.assertGreater(edited["stages"][-1]["max_abs"], 0)
        self.assertNotEqual(edited["output_samples"], baseline["output_samples"])

    def test_rejects_missing_or_partial_stages_without_creating_a_bundle(self):
        rows = [json.loads(line) for line in self.trace.read_text().splitlines()]
        for row in rows:
            if row.get("name") == "ffn_moe_down-0" and row.get("graph_epoch") == 2:
                row["capture_partial"] = True
        self.trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "complete persisted F32"):
            write_ffn_bundle(self.trace, self.model, self.bundle, 2, 0)
        self.assertFalse(self.bundle.exists())

    def test_missing_experts_are_rejected_instead_of_reusing_the_recorded_route(self):
        write_ffn_bundle(self.trace, self.model, self.bundle, 2, 0)
        with GGUF(self.bundle) as bundle:
            ranges = bundle.metadata_value_ranges()
        with self.bundle.open("r+b") as handle:
            for name in ("ffn_replay.original_expert_ids", "ffn_replay.observed_slot_ids"):
                _, start, end = ranges[name]
                handle.seek(start + 8)
                old = handle.read(end - start - 8)
                self.assertEqual(old, b"[2]")
                handle.seek(start + 8)
                handle.write(b"[0]")
        result = self.run_replay()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expert absent from this bundle: 2", result.stderr)

    def capture_projection(self, layers=1, replay=False, experts_used=1):
        model = write_tiny_moe(self.root / "projection.gguf", nonzero_ffn=True,
                               nonzero_attention=True, layers=layers, experts_used=experts_used)
        trace = self.root / "projection.jsonl"
        command = [NATIVE, "--model", str(model), "--output", str(trace),
                                 "--prompt", "Hello", "--gpu-layers", "0", "--n-predict", "0",
                                 "--filter", "ffn_", "--filter", "l_out", "--filter", "result_norm",
                                 "--save-tensor-data", "--save-logits", "--max-events", "512",
                   "--max-tensor-bytes", "65536", "--ctx-size", "128"]
        if replay:
            command += ["--replay-token", "3"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return trace, model

    def test_prefill_projects_actual_ffn_and_remains_independent_of_references(self):
        trace, model = self.capture_projection()
        report = write_ffn_bundle(trace, model, self.bundle, 1, 0, output_tokens=[2, 3, 69])
        self.assertEqual(report["phase"], "prefill")
        self.assertEqual(report["output_token_ids"], [2, 3, 69])
        # The bundle must execute without access to its source model.
        model.rename(self.root / "projection-offline.gguf")
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        baseline = json.loads(result.stdout)
        self.assertEqual(len(baseline["stages"]), 21)
        self.assertLess(max(stage["max_abs"] for stage in baseline["stages"]), 1e-5)
        self.assertTrue(any(v != 0 for v in baseline["projection"]["logits"]))
        with GGUF(self.bundle) as bundle:
            refs = [bundle.tensor("ref." + name) for name in
                    ("ffn_out", "l_out", "result_norm", "output_rows")]
        with self.bundle.open("r+b") as handle:
            for ref in refs:
                handle.seek(ref["file_offset"])
                handle.write(struct.pack("<f", 1000) * (ref["nbytes"] // 4))
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        poisoned = json.loads(result.stdout)
        self.assertEqual(poisoned["output_samples"], baseline["output_samples"])
        self.assertEqual(poisoned["projection"]["logits"], baseline["projection"]["logits"])
        self.assertGreater(poisoned["stages"][-1]["max_abs"], 990)
        result = self.run_replay("0")
        self.assertEqual(result.returncode, 0, result.stderr)
        edited = json.loads(result.stdout)
        self.assertNotEqual(edited["projection"]["logits"], baseline["projection"]["logits"])

    def test_rejects_multirow_prefill_and_unsupported_projection_inputs(self):
        trace, model = self.capture_projection(layers=2)
        with self.assertRaisesRegex(ValueError, "single-row prefill/decode"):
            write_ffn_bundle(trace, model, self.bundle, 1, 0)
        self.assertFalse(self.bundle.exists())

        for ids in ([], [2, 2], [True], [-1], [260], list(range(33))):
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    write_ffn_bundle(trace, model, self.bundle, 1, 1, ids)
                self.assertFalse(self.bundle.exists())
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        rows[0]["adapter_files"] = [{"path": "unrepresented-adapter.gguf"}]
        trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "without adapters"):
            write_ffn_bundle(trace, model, self.bundle, 1, 1, [2, 3])
        self.assertFalse(self.bundle.exists())

    def test_decode_projects_the_matching_saved_logit_row(self):
        trace, model = self.capture_projection(replay=True)
        exported = write_ffn_bundle(trace, model, self.bundle, 2, 0, [2, 3, 69])
        self.assertEqual(exported["phase"], "decode")
        result = self.run_replay()
        self.assertEqual(result.returncode, 0, result.stderr)
        replay = json.loads(result.stdout)
        self.assertEqual(replay["phase"], "decode")
        self.assertEqual(len(replay["stages"]), 21)
        self.assertLess(max(s["max_abs"] for s in replay["stages"]), 1e-5)

    def evaluate(self, **options):
        return replay_ffn_bundle(self.bundle,Path(NATIVE).with_name("gguf-ffn-replay"),**options)

    def test_margin_direction_matches_finite_differences_and_ignores_poisoned_references(self):
        trace, model = self.capture_projection()
        write_ffn_bundle(trace, model, self.bundle, 1, 0, [2, 3, 69])
        devices = json.loads(trace.read_text().splitlines()[0])["available_backend_devices"]
        for backend in (b for b in ("CPU","MTL0") if b in devices):
            with self.subTest(backend=backend):
                baseline = self.evaluate(backend=backend,margin_pairs=[[2,3]])
                gradient = baseline["margin_directions"][0]
                length = gradient["l2"]
                self.assertGreater(length,0)
                steps = []
                for sign in (1,-1):
                    delta = {e["expert_id"]:[sign*.05*g/length for g in e["values"]] for e in gradient["experts"]}
                    actual = self.evaluate(backend=backend,gate_deltas=delta)
                    scores = actual["projection"]["logits"]
                    steps.append(scores[0]-scores[1])
                derivative = (steps[0]-steps[1])/.1
                self.assertAlmostEqual(derivative,length,delta=max(1e-7,length*.005))
        baseline = self.evaluate(margin_pairs=[[2,3]])
        with GGUF(self.bundle) as bundle:
            refs = [bundle.tensor("ref."+n) for n in ("ffn_norm","ffn_out","l_out","result_norm","output_rows")]
        with self.bundle.open("r+b") as handle:
            for ref in refs:
                handle.seek(ref["file_offset"])
                handle.write(struct.pack("<f",1000)*(ref["nbytes"]//4))
        poisoned = self.evaluate(margin_pairs=[[2,3]])
        self.assertEqual(poisoned["margin_directions"],baseline["margin_directions"])

    def test_gate_changes_follow_original_experts_and_report_missing_ids(self):
        trace, model = self.capture_projection(experts_used=2)
        write_ffn_bundle(trace, model, self.bundle, 1, 0, [2,3,69])
        baseline = self.evaluate()
        self.assertEqual(baseline["selected_expert_ids"],[2,0])
        absent = self.evaluate(gate_scale=0,expert_ids=[1],gate_deltas={1:[.1]*32})
        self.assertEqual(absent["unreached_expert_ids"],[1])
        self.assertEqual(absent["matched_expert_ids"],[])
        self.assertFalse(absent["gate_delta_applied"])
        self.assertEqual(absent["projection"],baseline["projection"])
        edited = self.evaluate(gate_scale=0,expert_ids=[2])
        partial = self.evaluate(gate_scale=0,expert_ids=[1,2])
        self.assertEqual(partial["unreached_expert_ids"],[1])
        self.assertEqual(partial["matched_expert_ids"],[2])
        self.assertEqual(edited["projection"],partial["projection"])
        self.assertNotEqual(edited["projection"],baseline["projection"])
        for options in ({"gate_deltas":{2:[1]}},{"expert_ids":[3]},
                        {"gate_deltas":{2:[float("nan")]*32}},{"margin_pairs":[[2,4]]},
                        {"record_gate_products":1}):
            with self.subTest(options=options),self.assertRaises(ValueError):
                self.evaluate(**options)

    def test_recorded_gate_products_are_computed_and_references_do_not_drive_them(self):
        trace, model = self.capture_projection()
        write_ffn_bundle(trace, model, self.bundle, 1, 0, [2,3,69])
        baseline = self.evaluate(record_gate_products=True)
        products = baseline["gate_products"]
        self.assertEqual(len(products["normalized_input"]),32)
        self.assertTrue(products["cpu_reference"]["applicable"])
        self.assertEqual(products["cpu_reference"]["input_type"],"f32")
        self.assertEqual(products["cpu_reference"]["effective_input_values"],products["normalized_input"])
        actual = self.evaluate(record_gate_products=True,gate_deltas={2:[.125]*32})
        for a,b in zip(products["experts"][0]["values"],actual["gate_products"]["experts"][0]["values"]):
            self.assertAlmostEqual(b-a,.125,places=6)
        with GGUF(self.bundle) as packed:
            refs=[packed.tensor("ref."+n) for n in ("ffn_norm","ffn_moe_gate")]
        with self.bundle.open("r+b") as handle:
            for ref in refs:
                handle.seek(ref["file_offset"]);handle.write(struct.pack("<f",1000)*(ref["nbytes"]//4))
        poisoned=self.evaluate(record_gate_products=True)
        self.assertEqual(poisoned["gate_products"],baseline["gate_products"])
