"""Completed diagnostic logs retain all logical bytes under a physical storage cap."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

from gguf_debugger.log_storage import bound_log_storage


@unittest.skipUnless(sys.platform=="darwin","Lossless filesystem compression requires Darwin")
class LogStorageTests(unittest.TestCase):
    def test_large_repetitive_log_keeps_every_byte_and_can_be_read_at_the_same_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"native.log";original=(b"create_tensor: diagnostic-only repeated line\n"*6000)+b"WARNING: preserve this message\n"
            path.write_bytes(original);before=path.stat().st_blocks*512
            result=bound_log_storage(path)
            self.assertEqual(path.read_bytes(),original);self.assertEqual(result["logical_bytes"],len(original))
            self.assertTrue(result["logical_content_unchanged"]);self.assertLessEqual(result["allocated_bytes"],65536)
            self.assertLess(result["allocated_bytes"],before)
            again=bound_log_storage(path);self.assertEqual(result["sha256"],again["sha256"])
            self.assertEqual(again["method"],"existing allocation")

    def test_incompressible_or_logically_oversized_log_is_preserved_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"native.log";original=os.urandom(262144);path.write_bytes(original)
            with self.assertRaisesRegex(ValueError,"logical byte"):
                bound_log_storage(path,max_logical_bytes=65536)
            with self.assertRaisesRegex(ValueError,"allocated byte"):
                bound_log_storage(path)
            self.assertEqual(path.read_bytes(),original);self.assertFalse(list(Path(directory).glob(".log-storage-*")))
