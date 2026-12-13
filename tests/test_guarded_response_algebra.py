import tempfile
from pathlib import Path
import unittest
from unittest import mock
import numpy as np
from experiments.guarded_response_algebra import solve
from experiments.audit_full_response_receipt import eigen_minimum
from experiments.guarded_response_study import run


class GuardedResponseAlgebraTests(unittest.TestCase):
    def test_new_guard_exactly_zero_old_duplicate_retained_and_matches_spectral_metric(self):
        a=np.array([[1.,0,0],[1.,0,0],[1.,1,0]])
        b=np.array([[1.,2,3],[1.,2,3],[0,0,0.]])
        cal=np.array([[1.,1,1],[0,0,1.]])
        u,cert=solve(a,b,cal);np.testing.assert_allclose(a@u,b,atol=1e-12)
        self.assertEqual(cert['rows'],3);self.assertEqual(cert['rank'],2)
        c=cal/np.linalg.norm(cal,axis=1)[:,None];g=np.eye(3)+1000*c.T@c/2
        for i in range(3):np.testing.assert_allclose(eigen_minimum(a,b[:,i],g)[0],u[:,i],atol=1e-10)
        self.assertFalse(cert['iterative_optimizer_used']);self.assertFalse(cert['classical_training_applied'])

    def test_explicit129_rows_with_consistent_duplicate_and_three_rhs(self):
        rng=np.random.default_rng(104);a=rng.normal(size=(128,140));a=np.vstack([a,a[0]])
        b=rng.uniform(.1,1.,size=(128,3));b=np.vstack([b,b[0]]);cal=rng.normal(size=(4,140))
        original=[v.copy() for v in (a,b,cal)];u,c=solve(a,b,cal)
        self.assertEqual(c['rows'],129);self.assertEqual(c['rank'],128);self.assertEqual(c['nullity'],12)
        self.assertLess(np.max(np.abs(a@u-b)),1e-9)
        for x,y in zip((a,b,cal),original):np.testing.assert_array_equal(x,y)

    def test_incompatible_duplicate_rejected_without_fallback(self):
        a=[[1.,0],[1.,0]];b=[[1.,2,3],[2.,2,3]]
        with self.assertRaisesRegex(ValueError,'certificate'):solve(a,b,[[1.,1]])

    def test_zero_calibration_nonfinite_wrong_rhs_and_explicit_caps_rejected(self):
        for a,b,c in [([[1.,0]],[[1.,2,3]],[[0.,0]]),([[float('nan'),0]],[[1.,2,3]],[[1.,0]]),
                      ([[1.,0]],[[1.,2]],[[1.,0]]),(np.ones((193,2)),np.zeros((193,3)),[[1.,0]]),
                      (np.ones((1,513)),[[1.,2,3]],np.ones((1,513)))]:
            with self.assertRaises(ValueError):solve(a,b,c)

    def test_real_source_fit_cannot_restart_after_attempt_or_plan(self):
        for name in ('attempt.json','response-plan.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/name).write_text('{}')
                with mock.patch('experiments.guarded_response_study.verify'),mock.patch('experiments.guarded_response_study.solve',side_effect=AssertionError('must not derive')):
                    with self.assertRaisesRegex(ValueError,'restart'):run(p)
