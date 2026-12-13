import errno
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gguf_debugger.cow_logits import copy_cow_logits
from gguf_debugger.last_ffn import sha
from gguf_debugger.provenance import source_stat


@unittest.skipUnless(sys.platform == 'darwin', 'Darwin clonefile required')
class CowLogitsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw, self.reference, self.out = [self.root / n for n in ('raw', 'reference', 'copy')]
        self.a = np.arange(48, dtype='<f4').reshape(3, 16)
        self.b = self.a.copy()
        self.a[:, 4] += .5
        self.a[0, 8] = -0.0
        self.b[0, 8] = 0.0
        self.write()

    def write(self):
        self.raw.write_bytes(self.a.tobytes())
        self.reference.write_bytes(self.b.tobytes())
        self.args = dict(raw_sha256=sha(self.raw), reference_sha256=sha(self.reference),
                         vocab_size=16, edited_token_ids=[4, 8])

    def call(self, **kwargs):
        return copy_cow_logits(self.raw, self.reference, self.out, **{**self.args, **kwargs})

    def clean(self):
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.glob('.logits-cow-*')), [])

    def test_full_bits_signed_zero_independent_inode_and_unchanged_inputs(self):
        stamps = [source_stat(p) for p in (self.raw, self.reference)]
        receipt = self.call()
        self.assertEqual(self.out.read_bytes(), self.raw.read_bytes())
        self.assertEqual(receipt['patched_float_words'], 4)
        self.assertEqual(receipt['prediction_rows'], 3)
        self.assertFalse(receipt['matching_history_provenance_verified'])
        for p, stamp in zip((self.raw, self.reference), stamps):
            self.assertEqual(source_stat(p), stamp)
            self.assertNotEqual(self.out.stat().st_ino, p.stat().st_ino)
        self.assertEqual(self.out.stat().st_nlink, 1)
        self.assertEqual(list(self.root.glob('.logits-cow-*')), [])

    def test_unedited_signed_zero_change_rejected_before_clone(self):
        with patch('gguf_debugger.cow_logits._clone') as clone:
            with self.assertRaisesRegex(ValueError, 'Unedited'):
                self.call(edited_token_ids=[4])
            clone.assert_not_called()
        self.clean()

    def test_nonfinite_selected_or_unselected_words_rejected(self):
        for column in (4, 5):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(column=column, value=value):
                    old = self.a[1, column]
                    self.a[1, column] = value
                    self.write()
                    with self.assertRaisesRegex(ValueError, 'finite'):
                        self.call()
                    self.a[1, column] = old
                    self.clean()

    def test_invalid_dimensions_columns_and_hashes(self):
        bad = [dict(vocab_size=True), dict(vocab_size=1), dict(vocab_size=262145),
               dict(edited_token_ids=[]), dict(edited_token_ids=[4, 4]),
               dict(edited_token_ids=[True]), dict(edited_token_ids=[16]),
               dict(raw_sha256='0'*64), dict(reference_sha256='0'*64)]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.call(**kwargs)
            self.clean()

    def test_incomplete_and_excess_rows_rejected(self):
        for raw in (b'123', np.zeros((65, 16), dtype='<f4').tobytes()):
            self.raw.write_bytes(raw)
            self.reference.write_bytes(raw)
            with self.assertRaises(ValueError):
                self.call(raw_sha256=sha(self.raw), reference_sha256=sha(self.reference))
            self.clean()

    def test_input_overwrite_existing_and_dangling_symlink_rejected(self):
        with self.assertRaises(ValueError):
            copy_cow_logits(self.raw, self.reference, self.raw, **self.args)
        self.out.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            self.call()
        self.assertEqual(self.out.read_bytes(), b'keep')
        self.out.unlink()
        self.out.symlink_to(self.root / 'missing')
        with self.assertRaises(FileExistsError):
            self.call()

    def test_low_reserve_prevents_clone(self):
        with patch('gguf_debugger.cow_logits.shutil.disk_usage', return_value=type('Usage', (), {'free': 1})()), patch('gguf_debugger.cow_logits._clone') as clone:
            with self.assertRaisesRegex(ValueError, 'reserve'):
                self.call()
            clone.assert_not_called()
        self.clean()

    def test_unsupported_or_enospc_never_falls_back(self):
        for error in (errno.ENOSPC, errno.ENOTSUP):
            with patch('gguf_debugger.cow_logits._clone', side_effect=OSError(error, 'injected')):
                with self.assertRaises(OSError):
                    self.call()
            self.clean()

    def test_fsync_failure_preserves_inputs_and_leaves_no_output(self):
        stamps = [source_stat(p) for p in (self.raw, self.reference)]
        with patch('gguf_debugger.cow_logits.os.fsync', side_effect=OSError(errno.ENOSPC, 'injected')):
            with self.assertRaises(OSError):
                self.call()
        self.assertEqual(stamps, [source_stat(p) for p in (self.raw, self.reference)])
        self.clean()

    def test_late_raw_mutation_prevents_publication(self):
        def mutate():
            with self.raw.open('r+b') as f:
                f.write(b'xxxx')
        with self.assertRaises(ValueError):
            self.call(pre_publish=mutate)
        self.clean()

    def test_late_reference_mutation_prevents_publication(self):
        def mutate():
            with self.reference.open('r+b') as f:
                f.write(b'xxxx')
        with self.assertRaises(ValueError):
            self.call(pre_publish=mutate)
        self.clean()

    def test_private_clone_corruption_prevents_publication(self):
        def mutate():
            with next(self.root.glob('.logits-cow-*/logits.bin')).open('r+b') as f:
                f.write(b'xxxx')
        with self.assertRaises(ValueError):
            self.call(pre_publish=mutate)
        self.clean()

    def test_racing_destination_is_preserved(self):
        with self.assertRaises(FileExistsError):
            self.call(pre_publish=lambda: self.out.write_bytes(b'other'))
        self.assertEqual(self.out.read_bytes(), b'other')
        self.assertEqual(list(self.root.glob('.logits-cow-*')), [])

    def test_identical_buffers_require_no_patch(self):
        self.a = self.b.copy()
        self.write()
        result = self.call()
        self.assertEqual(result['patched_float_words'], 0)
        self.assertEqual(self.out.read_bytes(), self.raw.read_bytes())


if __name__ == '__main__':
    unittest.main()
