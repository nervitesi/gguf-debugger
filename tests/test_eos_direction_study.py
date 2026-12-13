from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.eos_direction_study import ray_interval,run
from experiments.readout_margin_qp import solve


class EOSDirectionStudyTests(unittest.TestCase):
    def test_full_ray_interval_includes_upper_and_lower_competitor_bounds(self):
        alpha,p=ray_interval([[2.,-1.],[1.,-2.]],[[4.,-8.],[1.,-10.]])
        self.assertEqual(p['lower'],2.);self.assertEqual(p['upper'],5.)
        self.assertGreater(alpha,2.);self.assertLess(alpha,5.);self.assertLessEqual(p['maximum_violation'],0.)

    def test_unbounded_ray_and_zero_slopes_with_nonpositive_bounds(self):
        alpha,p=ray_interval([[2.,0.]],[[-1.,0.]])
        self.assertIsNone(p['upper']);self.assertEqual(alpha,1.01)

    def test_infeasible_zero_slope_intervals_shapes_and_nonfinite_rejected(self):
        for slopes,bounds in [([[0.]],[[1.]]),([[1.,-1.]],[[3.,-2.]]),([[1.]],[[1.,2.]]),([[float('nan')]],[[1.]])]:
            with self.assertRaises(ValueError):ray_interval(slopes,bounds)

    def test_certified_direction_meets_all_states_not_just_one_largest_logit(self):
        # Two states, two effective competing readout rows; one unit key.
        normals=np.array([[1.,0.],[0.,1.]])
        bounds=np.array([[1.,.1],[.1,2.]])
        def oracle(d):
            violation=bounds-normals@d[:,0];i,j=np.unravel_index(np.argmax(violation),violation.shape)
            return {'key':(int(i),int(j)),'left':normals[j],'right':np.array([1.]),'bound':float(bounds[i,j])}
        d,p=solve(np.eye(2),np.array([[2.]]),np.array([[3.],[3.]]),oracle)
        np.testing.assert_allclose(d[:,0],[1.,2.]);self.assertLessEqual(p['maximum_primal_violation'],1e-7)

    def test_any_attempt_plan_or_failure_refuses_restarting_a_source_fit(self):
        for f in ('attempt.json','direction-plan.json','failure.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/f).write_text('{}')
                with mock.patch('experiments.eos_direction_study.verify'),mock.patch('experiments.eos_direction_study.solve',side_effect=AssertionError('must not refit')):
                    with self.assertRaisesRegex(ValueError,'restart'):run(p)
