"""Correctness and bounded-access tests for a read-only GGUF inspector."""

import hashlib
import math
from pathlib import Path
import struct
import tempfile
import tracemalloc
import unittest

from gguf_debugger.reader import GGUF
from fixture_gguf import (ARRAY, STRING, UINT32, F32_VALUES, Q4_BLOCK, Tensor,
                          make_gguf, small_fixture, string)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "sample.gguf"
        self.fixture = small_fixture()
        self.fixture.write(self.path)

    def test_real_f32_values_and_ggml_dimensions(self):
        with GGUF(self.path) as model:
            tensor = model.tensor("dense.weight")
            self.assertEqual(list(tensor["shape"]), [3, 2])
            self.assertEqual(tensor["n_elements"], 6)
            self.assertEqual(tensor["nbytes"], 24)
            self.assertEqual(tensor["file_offset"], self.fixture.offsets["dense.weight"])
            result = model.read_tensor("dense.weight", start=1, count=3)
            self.assertEqual(result["mode"], "decoded")
            self.assertEqual(result["values"], list(F32_VALUES[1:4]))

    def test_q4_is_raw_block_data_not_mislabelled_float_weights(self):
        with GGUF(self.path) as model:
            tensor = model.tensor("blk.0.attn_q.weight")
            self.assertEqual(tensor["n_elements"], 32)
            self.assertEqual(tensor["nbytes"], 18)
            self.assertEqual(tensor["block_size"], 32)
            result = model.read_tensor("blk.0.attn_q.weight", start=17, count=1)
            self.assertEqual(result["mode"], "raw_quantized")
            self.assertNotIn("values", result)
            self.assertEqual(len(result["blocks"]), 1)
            self.assertEqual(result["blocks"][0]["block_index"], 0)
            self.assertEqual(bytes.fromhex(result["blocks"][0]["hex"]), Q4_BLOCK)

    def test_q4_range_crossing_block_boundary_reads_both_blocks(self):
        payload = Q4_BLOCK + struct.pack("<e", 0.25) + b"\x88" * 16
        make_gguf([Tensor("q.weight", (64,), 2, payload)]).write(self.path)
        with GGUF(self.path) as model:
            result = model.read_tensor("q.weight", start=31, count=2)
            self.assertEqual([b["block_index"] for b in result["blocks"]], [0, 1])
            self.assertEqual(b"".join(bytes.fromhex(b["hex"]) for b in result["blocks"]), payload)

    def test_metadata_array_is_a_bounded_preview(self):
        with GGUF(self.path) as model:
            entries = {item["key"]: item["value"] for item in model.metadata()["items"]}
            self.assertEqual(entries["general.name"], "Test italiano: città")
            array = entries["tokenizer.ggml.tokens"]
            self.assertEqual(array["length"], 24)
            self.assertEqual(array["preview"], [f"token_{i}" for i in range(8)])
            self.assertTrue(array["truncated"])

    def test_tensor_filter_and_pagination(self):
        with GGUF(self.path) as model:
            self.assertEqual([t["name"] for t in model.tensors(pattern="attn")["items"]],
                             ["blk.0.attn_q.weight"])
            page = model.tensors(offset=1, limit=1)
            self.assertEqual(page["total"], 2)
            self.assertEqual([t["name"] for t in page["items"]], ["blk.0.attn_q.weight"])

    def test_validation_and_hash_do_not_modify_the_source(self):
        original = self.path.read_bytes()
        with GGUF(self.path) as model:
            self.assertTrue(model.validate()["ok"])
            self.assertEqual(model.fingerprint(), hashlib.sha256(original).hexdigest())
        self.assertEqual(self.path.read_bytes(), original)

    def test_unknown_tensor_and_invalid_ranges_are_rejected(self):
        with GGUF(self.path) as model:
            with self.assertRaises((KeyError, ValueError)):
                model.tensor("missing.weight")
            for start, count in [(-1, 1), (0, -1), (7, 1)]:
                with self.subTest(start=start, count=count):
                    with self.assertRaises(ValueError):
                        model.read_tensor("dense.weight", start=start, count=count)

    def test_invalid_magic_and_truncated_header_fail_during_parse(self):
        for data in [b"", b"GGUF", self.fixture.data[:23],
                     b"NOPE" + self.fixture.data[4:]]:
            with self.subTest(length=len(data), magic=data[:4]):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    GGUF(self.path)

    def test_declared_string_or_array_cannot_read_beyond_file(self):
        head = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
        broken = [
            head + struct.pack("<Q", 2**60),
            head + string("bad.array") + struct.pack("<IIQ", ARRAY, STRING, 2**60),
        ]
        for data in broken:
            with self.subTest(length=len(data)):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    GGUF(self.path)

    def test_payload_truncation_is_detected_and_not_decoded(self):
        fixture = make_gguf([Tensor("x", (4,), 0, struct.pack("<4f", 1, 2, 3, 4))])
        self.path.write_bytes(fixture.data[:-1])
        with GGUF(self.path) as model:
            validation = model.validate()
            self.assertFalse(validation["ok"])
            self.assertTrue(validation["errors"])
            with self.assertRaises(ValueError):
                model.read_tensor("x", start=0, count=4)

    def test_out_of_file_tensor_offset_is_detected(self):
        data = bytearray(self.fixture.data)
        struct.pack_into("<Q", data, self.fixture.offset_fields["dense.weight"], 2**40)
        self.path.write_bytes(data)
        with GGUF(self.path) as model:
            self.assertFalse(model.validate()["ok"])
            with self.assertRaises(ValueError):
                model.read_tensor("dense.weight", count=1)

    def test_overlapping_tensor_payloads_are_not_valid(self):
        fixture = make_gguf([
            Tensor("a", (8,), 0, b"\0" * 32),
            Tensor("b", (8,), 0, b"\0" * 32),
        ])
        data = bytearray(fixture.data)
        struct.pack_into("<Q", data, fixture.offset_fields["b"], 0)
        self.path.write_bytes(data)
        with GGUF(self.path) as model:
            self.assertFalse(model.validate()["ok"])

    def test_float_special_values_have_explicit_semantics(self):
        words = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000]
        make_gguf([Tensor("special", (4,), 0, struct.pack("<4I", *words))]).write(self.path)
        with GGUF(self.path) as model:
            values = model.read_tensor("special", count=4)["values"]
            self.assertEqual(values[0], 0.0)
            self.assertEqual(math.copysign(1, values[1]), -1.0)
            # Readers may represent non-finite values as strings for valid JSON.
            self.assertIn(values[2], (float("inf"), "inf", "+inf", "Infinity", "+Infinity"))
            self.assertIn(values[3], (float("-inf"), "-inf", "-Infinity"))

    def test_sparse_large_file_supports_partial_reads_without_full_allocation(self):
        # A 1 GiB logical tensor with just the header and last page allocated.
        elements = 1 << 28
        fixture = make_gguf([Tensor("large", (elements,), 0, b"")])
        fixture.write(self.path)
        with self.path.open("r+b") as stream:
            stream.truncate(fixture.data_offset + 4 * elements)
            stream.seek(fixture.data_offset + 4 * (elements - 2))
            stream.write(struct.pack("<2f", 12.5, -3.25))
        tracemalloc.start()
        try:
            with GGUF(self.path) as model:
                self.assertEqual(model.tensor("large")["n_elements"], elements)
                result = model.read_tensor("large", start=elements - 2, count=2)
                self.assertEqual(result["values"], [12.5, -3.25])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # A loose bound detects a whole-file Python read, without timing assertions.
        self.assertLess(peak, 16 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
