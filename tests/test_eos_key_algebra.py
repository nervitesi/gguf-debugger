from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.eos_key_algebra import solve
from experiments.eos_key_study import run


class EOSKeyAlgebraTests(unittest.TestCase):
    def test_zero_and_unit_rows_hold_and_metric_solution_is_independently_minimal(self):
        a=np.array([[1.,0.,1.,0.],[0.,1.,0.,1.]])
        u,proof=solve(a,[0.,1.],[[0.,1.,0.,0.]])
        self.assertLess(np.max(np.abs(a@u-[0.,1.])),1e-10)
        self.assertLess(abs(u[1]),.002);self.assertGreater(u[3],.998)
        self.assertFalse(proof['iterative_optimizer_used']);self.assertEqual(proof['rank'],2)
        n=np.array([0.,1.,0.,-1.]);g=np.diag([1.,1001.,1.,1.])
        self.assertGreater((u+n)@g@(u+n),u@g@u);self.assertGreater((u-n)@g@(u-n),u@g@u)

    def test_compatible_duplicate_retained_incompatible_duplicate_rejected(self):
        a=[[1.,0.,0.],[1.,0.,0.],[0.,1.,0.]]
        _,p=solve(a,[0.,0.,1.],[[0.,0.,1.]]);self.assertEqual(p['rows'],3);self.assertEqual(p['rank'],2)
        with self.assertRaises(ValueError):solve(a,[0.,1.,1.],[[0.,0.,1.]])

    def test_zero_calibration_nonfinite_and_outside_schema_targets_rejected(self):
        for a,b,c in [([[1.,0.]],[1.],[[0.,0.]]),([[float('nan'),0.]],[1.],[[1.,0.]]),([[1.,0.]],[2.],[[1.,0.]])]:
            with self.assertRaises(ValueError):solve(a,b,c)

    def test_source_solve_attempt_cannot_restart_implicitly(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'protocol.json').write_text('{}');(p/'attempt.json').write_text('{}')
            with mock.patch('experiments.eos_key_study.verify'),mock.patch('experiments.eos_key_study.solve',side_effect=AssertionError('must not refit')):
                with self.assertRaisesRegex(ValueError,'restart'):run(p)
