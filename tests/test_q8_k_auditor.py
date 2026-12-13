"""Hand-computed operands and adversarial claims for the separate Q8_K auditor."""
import copy
from fractions import Fraction
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from experiments.q8_k_reference import (
    audit_row, decode_q3_k, decode_q8_k, encode_q8_k, f32, q3_q8_dot,
)
from experiments.summarize_q8_k_audit import (
    audit_view, capture, load_json, payload, sha, verify_files, verify_historical_sources,
)


def q3_block(codes=None, scales=None, delta=.125):
    """Pack logical test coefficients, without a native encoder or production decoder."""
    codes = codes if codes is not None else [2] * 256
    scales = scales if scales is not None else [1] * 16
    result = bytearray(110)
    for i, code in enumerate(codes):
        result[i % 32] |= (code >= 0) << (i // 32)
        result[32+32*(i//128)+i % 32] |= (code & 3) << (2*((i % 128)//32))
    for g, scale in enumerate(scales):
        encoded = scale + 32
        result[96+g % 8] |= (encoded & 15) << (4*(g//8))
        result[104+g % 4] |= (encoded >> 4) << (2*(g//4))
    struct.pack_into("<e", result, 108, delta)
    return bytes(result)


def constant_case():
    raw_input = struct.pack("<256f", *([127.0] * 256))
    q8 = struct.pack("<f256b16h", -1.0, *([-127]*256), *([-2032]*16))
    weight = q3_block()
    # 256 * .25 * 127 = 8128, exactly representable in every arithmetic used here.
    row = {"observed_output": 8128.0, "cpu_vec_dot": 8128.0, "cpu_dot_minus_observed": 0.0,
           "decoded_f32_dot": 8128.0, "dot_minus_observed": 0.0,
           "effective_input_f32_dot": 8128.0, "input_quantization_delta": 0.0,
           "cpu_accumulation_delta": 0.0}
    return weight, raw_input, q8, row


class Q8KArithmeticTests(unittest.TestCase):
    def test_binary32_ties_subnormals_signs_and_overflow(self):
        self.assertEqual(f32(Fraction(1) + Fraction(1, 2**24)), 1.0)
        self.assertEqual(f32(Fraction(1) + Fraction(3, 2**24)), 1 + 2**-22)
        self.assertEqual(f32(Fraction(1, 2**150)), 0.0)
        self.assertEqual(f32(Fraction(3, 2**150)), 2**-148)
        self.assertEqual(struct.pack("<f", f32(Fraction(-1, 2**150))), b"\0\0\0\x80")
        for value in (float("inf"), float("nan"), 2**128):
            with self.subTest(value=value), self.assertRaises(ValueError):
                f32(value)

    def test_fma_rounds_once_at_cancellation(self):
        a, b = Fraction(1) + Fraction(1, 2**23), Fraction(1) - Fraction(1, 2**23)
        self.assertEqual(f32(a*b - 1), -(2**-46))
        self.assertEqual(f32(Fraction(f32(a*b)) - 1), 0.0)

    def test_signed_maximum_tie_uses_first_value(self):
        for maximum, sign in ((127.0, -1.0), (-127.0, 1.0)):
            values = [maximum, -maximum] + [0.0]*254
            encoded = encode_q8_k(struct.pack("<256f", *values))
            self.assertEqual(struct.unpack_from("<f", encoded)[0], sign)
            self.assertEqual(struct.unpack_from("<2b", encoded, 4), (-127, 127))

    def test_quantization_rounds_halfway_to_even(self):
        values = [127.0, .5, 1.5, 2.5, 3.5, -.5, -1.5, -2.5, -3.5] + [0.0]*247
        encoded = encode_q8_k(struct.pack("<256f", *values))
        self.assertEqual(struct.unpack_from("<9b", encoded, 4), (-127, 0, -2, -2, -4, 0, 2, 2, 4))
        self.assertEqual(struct.unpack_from("<h", encoded, 260)[0], -127)

    def test_zero_and_multiblock_encoding_and_group_sums(self):
        values = [0.0]*256 + [-127.0]*256
        encoded = encode_q8_k(struct.pack("<512f", *values))
        self.assertEqual(encoded[:292], bytes(292))
        self.assertEqual(encoded[292:], struct.pack("<f256b16h", 1.0, *([-127]*256), *([-2032]*16)))
        _, effective = decode_q8_k(encoded, 512)
        self.assertEqual(effective, values)

    def test_q3_all_signed_codes_and_six_bit_group_scales(self):
        codes = [i % 8 - 4 for i in range(256)]
        scales = [-32, -31, -17, -16, -1, 0, 1, 15, 16, 17, 30, 31, -8, 8, -24, 24]
        blocks, weights = decode_q3_k(q3_block(codes, scales), 256)
        self.assertEqual(blocks, [(.125, scales, codes)])
        self.assertEqual(weights, [.125*scales[i//16]*code for i, code in enumerate(codes)])

    def test_dot_multiblock_integer_sums_and_order(self):
        q8 = struct.pack("<f256b16h", .5, *([2]*256), *([32]*16))
        result = q3_q8_dot(q3_block()+q3_block(delta=-.25), q8+q8, 512)
        self.assertEqual([b["integer_dot"] for b in result["blocks"]], [1024, 1024])
        self.assertEqual(result["arm_neon_fma_dot"], -64.0)
        self.assertEqual(result["real_dot"], -64.0)

    def test_dot_fma_schedule_differs_from_rounded_multiply_then_add(self):
        weight = q3_block([1]+[0]*255, delta=1.0)
        first_scale = -(127.0 + 2**-16)
        first = struct.pack("<f256b16h", first_scale, 1, *([0]*255), 1, *([0]*15))
        second = struct.pack("<f256b16h", 1+2**-23, 127, *([0]*255), 127, *([0]*15))
        # FMA retains 127*(1+2**-23) - (127+2**-16) = -2**-23.
        result = q3_q8_dot(weight*2, first+second, 512)
        self.assertEqual(result["arm_neon_fma_dot"], -(2**-23))
        self.assertEqual(result["real_dot"], -(2**-23))
        self.assertEqual(f32(first_scale + Fraction(f32(127*Fraction(1+2**-23)))), 0.0)

    def test_complete_row_uses_captured_output_and_not_claimed_residual(self):
        weight, raw_input, q8, row = constant_case()
        result = audit_row(weight, raw_input, q8, row, 8128.0)
        self.assertEqual(result["residual"], 0.0)
        row["observed_output"] = 8127.0
        row["cpu_dot_minus_observed"] = 1.0
        row["dot_minus_observed"] = 1.0
        result = audit_row(weight, raw_input, q8, row, 8127.0)
        self.assertEqual(result["residual"], 1.0)

    def test_tampered_native_dot_and_residual_even_if_consistently_forged(self):
        weight, raw_input, q8, row = constant_case()
        for field in row:
            altered = dict(row)
            altered[field] += 1.0
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_row(weight, raw_input, q8, altered, 8128.0)
        forged = {**row, "cpu_vec_dot": 8129.0, "cpu_dot_minus_observed": 1.0,
                  "cpu_accumulation_delta": 1.0}
        with self.assertRaisesRegex(ValueError, "cpu_vec_dot"):
            audit_row(weight, raw_input, q8, forged, 8128.0)

    def test_single_ulp_native_dot_change_is_rejected(self):
        weight, raw_input, q8, row = constant_case()
        bits = struct.unpack("<I", struct.pack("<f", row["cpu_vec_dot"]))[0]
        row["cpu_vec_dot"] = struct.unpack("<f", struct.pack("<I", bits+1))[0]
        with self.assertRaisesRegex(ValueError, "cpu_vec_dot"):
            audit_row(weight, raw_input, q8, row, 8128.0)

    def test_altered_q8_scale_code_and_bsum_are_rejected(self):
        weight, raw_input, q8, row = constant_case()
        for offset in (0, 4, 260):
            altered = bytearray(q8)
            altered[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "Q8_K encoding"):
                audit_row(weight, raw_input, altered, row, 8128.0)
        altered = bytearray(q8)
        altered[260] ^= 1
        with self.assertRaisesRegex(ValueError, "bsums"):
            decode_q8_k(altered, 256)

    def test_altered_live_input_or_q3_codes_scales_rejected(self):
        weight, raw_input, q8, row = constant_case()
        altered = struct.pack("<f", 126.0)+raw_input[4:]
        with self.assertRaisesRegex(ValueError, "Q8_K encoding"):
            audit_row(weight, altered, q8, row, 8128.0)
        for offset in (0, 32, 96, 108):
            altered = bytearray(weight)
            altered[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                audit_row(altered, raw_input, q8, row, 8128.0)

    def test_incomplete_operands_invalid_width_and_nonfinite_data(self):
        weight, raw_input, q8, row = constant_case()
        for args in ((weight[:-1], q8, 256), (weight, q8[:-1], 256),
                     (weight, q8, 512), (weight, q8, True), (weight, q8, 0)):
            with self.subTest(args=args[2]), self.assertRaises(ValueError):
                q3_q8_dot(*args)
        for value in (float("inf"), float("nan"), 1e-40):
            with self.subTest(value=value), self.assertRaises(ValueError):
                encode_q8_k(struct.pack("<256f", *([value]*256)))
        for corrupted in (struct.pack("<e", float("nan")), struct.pack("<e", float("inf"))):
            with self.assertRaises(ValueError):
                decode_q3_k(weight[:108]+corrupted, 256)
        with self.assertRaises(ValueError):
            decode_q8_k(struct.pack("<f", float("nan"))+q8[4:], 256)
        with self.assertRaises(ValueError):
            encode_q8_k(raw_input[:-1])
        for field in row:
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_row(weight, raw_input, q8, {**row, field: float("nan")}, 8128.0)


class Q8KRecordingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.trace = self.root / "trace.jsonl"
        self.data = Path(str(self.trace)+".data.bin")
        self.source = self.root / "source.gguf"
        weight, self.raw_input, encoded, row = constant_case()
        self.source.write_bytes(bytes(13)+weight*8)
        self.data.write_bytes(self.raw_input+encoded+weight*2)
        def storage(offset, size):
            return {"data_file": self.data.name, "offset_bytes": offset, "bytes": size}
        self.tensor = {"name": "blk.0.ffn_gate_exps.weight", "dimensions": [256, 2, 4], "file_offset": 13}
        self.ids = [2, 0, 3, 1]
        self.gate = struct.pack("<8f", 0, 0, 0, 0, 8128, 8128, 0, 0)
        self.response = {"file_mapping": {"status": "mapped", "source": str(self.source),
            "tensor": self.tensor["name"], "tensor_file_offset": 13, "matrix_expert_id": 3,
            "row_bytes": 110, "rows": [{"output_channel": i, "row_file_offset": 673+i*110,
                "tile_quant_block_offset": 673+i*110, "tile_quant_block_bytes": 110,
                "first_scalar_in_quant_block": 0} for i in range(2)]},
            "weight_view": {"weight_shape": [256, 2, 4, 1], "weight_type": "q3_K",
                "weight_name": self.tensor["name"], "input_shape": [256, 1, 1, 1],
                "column_start": 0, "column_count": 128, "row_start": 0,
                "graph_epoch": 1, "activation_revision": 0, "operands_recorded": True,
                "token_row": 0, "routing_matrix_id_space": "original", "data_byte_order": "little",
                "output_buffer_backend": "CPU", "original_expert_id": 3, "matrix_expert_id": 3,
                "expert_slot": 2, "routing_original_ids": self.ids[:], "routing_matrix_ids": self.ids[:],
                "input_storage": storage(0, 1024), "input_values": [127.0]*128,
                "cpu_reference": {"status": "computed_reference", "input_type": "q8_K",
                    "is_captured_kernel_workspace": False, "comparison_includes_activation_edit": False,
                    "encoded_input_bytes": 292, "encoded_input_storage": storage(1024, 292),
                    "effective_input_values": [127.0]*128, "max_input_quantization_abs": 0},
                "rows": [{**row, "output_channel": i, "weights": [.25]*128,
                          "weight_storage": storage(1316+i*110, 110)} for i in range(2)]}}

    def invoke(self, response=None, backend="cpu"):
        return audit_view(self.trace, response or self.response, backend, self.source,
                          self.tensor, self.gate, self.ids, self.raw_input)

    def test_live_recording_binds_gguf_original_expert_and_captured_gate(self):
        result = self.invoke()
        self.assertEqual([r["row_file_offset"] for r in result["rows"]], [673, 783])
        self.assertEqual([r["residual"] for r in result["rows"]], [0, 0])

    def test_wrong_shapes_revision_backend_slot_or_original_id_rejected(self):
        changes = {"weight_shape": [256, 2, 3, 1], "input_shape": [128, 2, 1, 1],
                   "activation_revision": 1, "output_buffer_backend": "MTL0", "expert_slot": 1,
                   "original_expert_id": 2, "routing_original_ids": [2, 0, 1, 3],
                   "token_row": 1, "column_count": 129, "row_start": 1}
        for key, value in changes.items():
            altered = copy.deepcopy(self.response)
            altered["weight_view"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.invoke(altered)

    def test_forged_q8_provenance_previews_and_lengths_rejected(self):
        changes = {"is_captured_kernel_workspace": True, "comparison_includes_activation_edit": True,
                   "input_type": "q8_0", "encoded_input_bytes": 291, "status": "captured",
                   "effective_input_values": [126]*128, "max_input_quantization_abs": 1}
        for key, value in changes.items():
            altered = copy.deepcopy(self.response)
            altered["weight_view"]["cpu_reference"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.invoke(altered)

    def test_row_offset_reordering_truncation_and_source_tampering_rejected(self):
        altered = copy.deepcopy(self.response)
        altered["file_mapping"]["rows"][0]["row_file_offset"] += 110
        with self.assertRaises(ValueError):
            self.invoke(altered)
        altered = copy.deepcopy(self.response)
        altered["weight_view"]["rows"].reverse()
        with self.assertRaises(ValueError):
            self.invoke(altered)
        raw = self.data.read_bytes()
        self.data.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.invoke()
        self.data.write_bytes(raw)
        self.source.write_bytes(bytes(self.source.stat().st_size))
        with self.assertRaisesRegex(ValueError, "GGUF"):
            self.invoke()

    def test_wrong_gate_and_separate_input_captures_rejected(self):
        self.gate = struct.pack("<8f", *([0]*8))
        with self.assertRaisesRegex(ValueError, "gate capture"):
            self.invoke()
        self.raw_input = bytes(1024)
        with self.assertRaisesRegex(ValueError, "normalized-input capture"):
            self.invoke()

    def test_metal_has_no_q8_claim_and_uses_f32_reference(self):
        response = copy.deepcopy(self.response)
        response["weight_view"]["output_buffer_backend"] = "MTL0"
        response["weight_view"]["cpu_reference"] = {"status": "not_applicable_backend"}
        for row in response["weight_view"]["rows"]:
            for key in ("cpu_vec_dot", "cpu_dot_minus_observed", "effective_input_f32_dot",
                        "input_quantization_delta", "cpu_accumulation_delta"):
                del row[key]
        result = self.invoke(response, backend="metal")
        self.assertNotIn("arm_neon_fma_dot", result["rows"][0])
        response["weight_view"]["cpu_reference"]["encoded_input_storage"] = {}
        with self.assertRaisesRegex(ValueError, "Metal"):
            self.invoke(response, backend="metal")

    def test_bounded_payload_rejects_external_paths_bool_and_truncation(self):
        storage = self.response["weight_view"]["input_storage"]
        for change in ({"data_file": "../trace.jsonl.data.bin"}, {"offset_bytes": -1},
                       {"offset_bytes": True}, {"bytes": 65537}, {"bytes": True},
                       {"bytes": 1023}, {"offset_bytes": 10**8}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                payload(self.trace, {**storage, **change}, 1024)

    def test_logical_capture_uses_shape_not_strided_storage_span(self):
        self.data.write_bytes(self.gate)
        event = {"event": "tensor", "name": "gate", "graph_epoch": 1, "dtype": "f32",
                 "shape": [2, 4, 1, 1], "capture_partial": False,
                 "capture_layout": "ggml_logical_axis_0_fastest", "captured_bytes": 32,
                 "total_tensor_bytes": 1000, "data_offset_bytes": 0, "data_file": self.data.name}
        self.assertEqual(capture(self.trace, [event], "gate", 1, "f32")[1], self.gate)
        for changes in ({"capture_partial": True}, {"shape": [2, 4, 1]}, {"dtype": "i32"},
                        {"captured_bytes": 31}, {"shape": [True, 4, 1, 1]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                capture(self.trace, [{**event, **changes}], "gate", 1, "f32")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            capture(self.trace, [event, event], "gate", 1, "f32")

    def test_json_rejects_duplicate_and_nonfinite_values(self):
        path = self.root / "recording.json"
        for data in ('{"dot": 0, "dot": 1}', '{"dot": NaN}', '{"dot": Infinity}'):
            path.write_text(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                load_json(path)

    def test_primary_artifact_must_match_even_with_historical_git_blob(self):
        source = self.root / "experiments" / "audit.py"
        source.parent.mkdir()
        source.write_text("original\n")
        commands = (["init", "-q"], ["add", "experiments/audit.py"],
                    ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture"])
        for args in commands:
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        expected = {str(source): {"bytes": source.stat().st_size, "sha256": sha(source)}}
        verify_files(expected)
        source.write_text("modified\n")
        result = verify_historical_sources(self.root, commit, {"experiments/audit.py": expected[str(source)]["sha256"]})
        self.assertFalse(result["experiments/audit.py"]["current_matches_historical"])
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            verify_files(expected)
        with self.assertRaisesRegex(ValueError, "source-code only"):
            verify_historical_sources(self.root, commit, {"model.gguf": "0"*64})
        with self.assertRaisesRegex(ValueError, "blob changed"):
            verify_historical_sources(self.root, commit, {"experiments/audit.py": "0"*64})


if __name__ == "__main__":
    unittest.main()
