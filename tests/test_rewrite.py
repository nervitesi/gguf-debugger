import os
from pathlib import Path
import tempfile
import unittest

from fixture_gguf import write_tiny_qwen2
from gguf_debugger.reader import GGUF
from gguf_debugger.rewrite import ablate_ffn, drop_blocks


class ModelRewriteTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = write_tiny_qwen2(self.root / "source.gguf")

    def test_ablation_zeroes_only_the_selected_raw_tensor(self):
        original = self.source.read_bytes()
        with GGUF(self.source) as source:
            tensor = source.tensor("blk.0.ffn_down.weight")
        result = self.root / "ablated.gguf"
        ablate_ffn(self.source, result, [0])
        start, end = tensor["file_offset"], tensor["file_offset"] + tensor["nbytes"]
        self.assertEqual(result.read_bytes(), original[:start] + bytes(end - start) + original[end:])
        self.assertEqual(self.source.read_bytes(), original)

    def test_whole_block_export_renumbers_and_preserves_retained_payloads(self):
        result = self.root / "reduced.gguf"
        report = drop_blocks(self.source, result, [0])
        self.assertEqual(report["blocks_retained"], [1])
        self.assertLess(report["bytes"], report["original_bytes"])
        with GGUF(self.source) as source, GGUF(result) as reduced:
            self.assertTrue(reduced.validate()["complete"])
            self.assertEqual(reduced.inspect()["n_layers"], 1)
            self.assertEqual(reduced.tokenizer_fingerprint(), source.tokenizer_fingerprint())
            for row in reduced.tensors(limit=200)["items"]:
                name = row["name"]
                previous = source.tensor(name.replace("blk.0.", "blk.1.", 1))
                self.assertEqual(row["type_id"], previous["type_id"])
                self.assertEqual(row["shape"], previous["shape"])
                with self.source.open("rb") as before, result.open("rb") as after:
                    before.seek(previous["file_offset"])
                    after.seek(row["file_offset"])
                    self.assertEqual(before.read(previous["nbytes"]), after.read(row["nbytes"]))

    def test_rejects_existing_destination_and_removing_every_block(self):
        alias = self.root / "alias.gguf"
        os.link(self.source, alias)
        original = self.source.read_bytes()
        with self.assertRaises(FileExistsError):
            ablate_ffn(self.source, alias, [0])
        with self.assertRaisesRegex(ValueError, "At least one block"):
            drop_blocks(self.source, self.root / "all.gguf", [0, 1])
        self.assertEqual(self.source.read_bytes(), original)
