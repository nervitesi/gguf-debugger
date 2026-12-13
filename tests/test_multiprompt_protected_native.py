import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.multiprompt_protected_native import capture_owned, storage_budget
from experiments.teacher_protected_native import role_metrics
from gguf_debugger.last_ffn import sha
from gguf_debugger.provenance import source_stat


class MultipromptProtectionTests(unittest.TestCase):
    def test_storage_budget_includes_two_modes_and_retained_pages(self):
        c = {'replay': [1, 2]}
        small = storage_budget([c], [4])
        self.assertGreater(small, 1024**3 + 64 * 1024**2)
        self.assertGreater(storage_budget([c, c], [4]), small)
        self.assertGreater(storage_budget([c], [4, 27151]), small)

    def test_native_threshold_is_strict_and_preserves_argmax(self):
        a = np.array([2., 0., 1.], dtype='<f4')
        b = a.copy(); b[1] = .0010001
        self.assertFalse(role_metrics(a, b, [1])['passed'])
        b[1] = .000999
        self.assertTrue(role_metrics(a, b, [1])['passed'])
        a = np.array([0., .0001], dtype='<f4')
        b = np.array([.0002, .0001], dtype='<f4')
        self.assertFalse(role_metrics(a, b, [0])['passed'])

    def fixture(self, root):
        case = {'id': 'fresh', 'replay': [], 'base_on': str(root / 'reference.jsonl')}
        reference = Path(case['base_on'] + '.logits.bin')
        a = np.zeros((1, 151936), dtype='<f4')
        reference.write_bytes(a.tobytes())
        a[0, 4] = .25
        raw = a.tobytes()
        p = {'model': 'no native model loaded', 'edited_token_ids': [4],
             'input_bindings': {str(reference): {'sha256': sha(reference)}}}
        header = [{'prompt_token_ids': [17], 'replay_token_ids': []}]
        frames = [{'input_position': 0, 'input_token_id': 17}]
        def fake_capture(d, c, label, model, on, protocol):
            path = d / (c['id'] + '-' + label + '.jsonl')
            path.write_text('new own capture')
            Path(str(path) + '.logits.bin').write_bytes(raw)
            return str(path)
        return case, p, raw, header, frames, fake_capture, reference

    def test_only_fresh_capture_replaced_and_reference_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c, p, raw, header, frames, create, reference = self.fixture(root)
            stamp = source_stat(reference)
            with patch('experiments.multiprompt_protected_native.capture', side_effect=create), patch('experiments.multiprompt_protected_native.trace', return_value=(header, frames, raw)):
                path, receipt = capture_owned(root, c, 'OFF', False, p)
                self.assertEqual(Path(path + '.logits.bin').read_bytes(), raw)
                self.assertTrue(receipt.is_file())
                with self.assertRaisesRegex(ValueError, 'existing'):
                    capture_owned(root, c, 'OFF', False, p)
            self.assertEqual(source_stat(reference), stamp)
            self.assertFalse(Path(path + '.COW-new').exists())

    def test_existing_sidecar_prevents_any_native_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c, p, *_ = self.fixture(root)
            old = root / 'fresh-OFF.jsonl.logits.bin'
            old.write_bytes(b'old archive')
            with patch('experiments.multiprompt_protected_native.capture') as native:
                with self.assertRaises(ValueError):
                    capture_owned(root, c, 'OFF', False, p)
                native.assert_not_called()
            self.assertEqual(old.read_bytes(), b'old archive')

    def test_packing_failure_keeps_actual_raw_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c, p, raw, header, frames, create, reference = self.fixture(root)
            with patch('experiments.multiprompt_protected_native.capture', side_effect=create), patch('experiments.multiprompt_protected_native.trace', return_value=(header, frames, raw)), patch('experiments.multiprompt_protected_native.copy_cow_logits', side_effect=OSError(errno.ENOSPC, 'injected')):
                with self.assertRaises(OSError):
                    capture_owned(root, c, 'OFF', False, p)
            self.assertEqual((root / 'fresh-OFF.jsonl.logits.bin').read_bytes(), raw)
            self.assertFalse((root / 'fresh-OFF.packing.json').exists())


if __name__ == '__main__':
    unittest.main()
