"""Admission gates for the E1 candidate, with no inference and no real GGUF."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    scipy = None

if scipy is not None:
    from research.e1 import admission as ad


@unittest.skipUnless(scipy, 'Requires NumPy and SciPy')
class TestAdmission(unittest.TestCase):
    def setUp(self):
        self.hidden = np.eye(2)
        self.table = dict(H=self.hidden.copy(), labels=np.array([-1, 0]), winner=np.array([1, 1]),
                          row_ids=np.array([0]), active=np.array([True]))
        self.base = np.array([[0, .0003], [0, 1.]], dtype='<f4')
        self.after = np.array([[0, .0003], [2, 1.]], dtype='<f4')
        self.stored = np.array([[0, 2]], dtype='<f2')

    def check(self):
        return ad.measure(self.table, self.stored, [0, 1], [0, 1], self.base, self.after, self.hidden)

    def test_exact_margin_and_other_bytes(self):
        self.assertEqual(self.check(), dict(drift=0., margin=1., prediction_error=0.))
        self.after[1, 1] = np.nextafter(np.float32(1.), np.float32(0.))
        with self.assertRaisesRegex(ValueError, 'Other columns'):
            self.check()

    def test_drift_and_protected_winner_are_separate(self):
        self.after[0, 0] = -.0015
        with self.assertRaisesRegex(ValueError, 'drift'):
            self.check()
        self.after[0, 0] = .0004
        with self.assertRaisesRegex(ValueError, 'Protected winner'):
            self.check()

    def test_margin_and_hidden_identity(self):
        self.after[1, 0] = 1.999
        with self.assertRaisesRegex(ValueError, 'teacher margin'):
            self.check()
        self.hidden[0, 0] = .9
        with self.assertRaisesRegex(ValueError, 'hidden states'):
            self.check()

    def test_placebo_never_gets_a_teacher_exception(self):
        self.table['labels'][:] = -1
        with self.assertRaisesRegex(ValueError, 'drift'):
            self.check()
        self.after[:] = self.base
        self.stored[:] = 0.
        self.assertIsNone(self.check()['margin'])

    def test_refuse_partial_before_opening_matrix(self):
        with patch.object(ad.c, 'verify_primary'), patch.object(ad.audit, 'check_arm',
                                                               return_value={'eligible': False}):
            with self.assertRaisesRegex(ValueError, 'No complete'):
                ad.admitted_table('edit_TC_on_A')

    def test_byte_comparison_including_tail_and_inode(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'old', Path(tmp)/'new'
            src.write_bytes(b'AB1234tail')
            dst.write_bytes(b'AB12cdtail')
            patches = [(1, b'34', b'cd')]
            ad.compare_bytes(src, dst, 2, patches)
            with self.assertRaisesRegex(ValueError, 'clone'):
                ad.compare_bytes(src, src, 2, patches)
            dst.write_bytes(b'AB12cdtaix')
            with self.assertRaisesRegex(ValueError, 'Undeclared'):
                ad.compare_bytes(src, dst, 2, patches)
            dst.write_bytes(b'AB12cxtail')
            with self.assertRaisesRegex(ValueError, 'row bytes'):
                ad.compare_bytes(src, dst, 2, patches)
