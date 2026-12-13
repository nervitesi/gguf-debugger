"""Check the encoded CPU operand independently, including signs and zero blocks."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from experiments.weight_numerics_research import independent_q8_k

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE for CPU numerical references")
class WeightNumericsTests(unittest.TestCase):
    def invoke(self, path, kind, width, row_bytes, values):
        payload = path / "operands.bin"
        payload.write_bytes(struct.pack(f"<{width}f", *values)+row_bytes)
        request = {"weight_type": kind, "width": width, "column_start": 0,
                   "column_count": min(width, 128),
                   "input": {"file": str(payload), "offset_bytes": 0, "bytes": width*4},
                   "weights": [{"file": str(payload), "offset_bytes": width*4, "bytes": len(row_bytes)}]}
        helper = Path(NATIVE).resolve().with_name("gguf-weight-product")
        return subprocess.run([str(helper)], input=json.dumps(request), text=True,
                              capture_output=True, timeout=10), request

    def test_q3_q6_signed_input_and_zero_blocks_match_independent_q8_k(self):
        q3 = bytes([255])*32+bytes([170])*64+bytes([17])*8+bytes([170])*4+struct.pack("<e", .125)
        q6 = bytes([34])*128+bytes([170])*64+bytes([1])*16+struct.pack("<e", .125)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, row in (("q3_K", q3), ("q6_K", q6)):
                for values in ([0.0]*256, [struct.unpack("<f", struct.pack("<f", (i%37-18)*.07))[0] for i in range(256)]):
                    process, _ = self.invoke(root, kind, 256, row, values)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    result = json.loads(process.stdout)
                    encoded, decoded = independent_q8_k(values)
                    self.assertEqual(result["input_type"], "q8_K")
                    self.assertEqual(result["encoded_input_hex"], encoded.hex())
                    self.assertEqual(result["effective_input_values"], decoded[:128])
                    dot = sum(.25*x for x in decoded)
                    self.assertAlmostEqual(result["rows"][0]["effective_input_f32_dot"], dot, places=10)
                    self.assertLess(abs(result["rows"][0]["cpu_vec_dot"]-dot), 2e-5)

    def test_reference_rejects_invalid_ranges_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process, request = self.invoke(root, "f32", 32, struct.pack("<32f", *([.25]*32)), [1.0]*32)
            self.assertEqual(process.returncode, 0, process.stderr)
            helper = Path(NATIVE).resolve().with_name("gguf-weight-product")
            for change in ({"width": 8193}, {"width": True}, {"weight_type": "q2_K"}, {"column_count": 129}):
                invalid = {**request, **change}
                result = subprocess.run([str(helper)], input=json.dumps(invalid), text=True, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
            process, _ = self.invoke(root, "f32", 32, struct.pack("<32f", *([.25]*32)), [float("inf")]*32)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("nonfinite", process.stderr)
            q6 = bytes([34])*128+bytes([170])*64+bytes([1])*16+struct.pack("<e", .125)
            process, _ = self.invoke(root, "q6_K", 256, q6, [1e-40]*256)
            self.assertEqual(process.returncode, 1)
            self.assertIn("finite range", process.stderr)

    def test_other_supported_cpu_encodings_have_known_constant_weights(self):
        rows = {"f32": struct.pack("<32f", *([.25]*32)),
                "f16": struct.pack("<32e", *([.25]*32)),
                "bf16": struct.pack("<32H", *([0x3e80]*32)),
                "q4_0": struct.pack("<e", .125)+bytes([0xaa])*16,
                "q8_0": struct.pack("<e", .125)+bytes([2])*32}
        with tempfile.TemporaryDirectory() as directory:
            for kind, row in rows.items():
                process, _ = self.invoke(Path(directory), kind, 32, row, [1.0]*32)
                self.assertEqual(process.returncode, 0, process.stderr)
                result = json.loads(process.stdout)
                self.assertEqual(result["rows"][0]["decoded_f32_dot"], 8.0)
                effective = (struct.unpack("<e", struct.pack("<e", 1/127))[0]*127
                             if result["input_type"] == "q8_0" else 1.0)
                self.assertLess(abs(result["rows"][0]["cpu_vec_dot"]-8*effective), 2e-5)
