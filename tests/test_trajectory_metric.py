import unittest
import numpy as np
from gguf_debugger.trajectory_metric import calibration_metrics,matrix_energy,matching_prediction_frames


class TrajectoryMetricTests(unittest.TestCase):
    def test_case_balancing_prefill_decode_and_token_weights_are_different(self):
        a=np.eye(2);b=np.array([[1.,0.]]*4);metrics,r=calibration_metrics([a,b])
        np.testing.assert_allclose(metrics['prefill'],np.diag([1001.,1.]))
        np.testing.assert_allclose(metrics['trajectory_balanced'],np.diag([751.,251.]))
        np.testing.assert_allclose(metrics['decode_balanced'],np.diag([501.,501.]))
        np.testing.assert_allclose(metrics['token_pooled'],np.diag([1+1000*5/6,1+1000/6]))
        self.assertEqual(r['prefill_rank'],1);self.assertEqual(r['all_frames_rank'],2)
        self.assertAlmostEqual(r['case_balanced_decode_fraction_outside_prefill_span'],.5)

    def test_longer_trajectory_cannot_dominate_case_balanced_metric(self):
        a=np.eye(2);b=np.array([[1.,0.]]*4);before,_=calibration_metrics([a,b]);after,_=calibration_metrics([np.repeat(a,2,axis=0),b])
        np.testing.assert_allclose(before['trajectory_balanced'],after['trajectory_balanced']);self.assertFalse(np.allclose(before['token_pooled'],after['token_pooled']))

    def test_energy_matches_independent_full_kronecker_quadratic(self):
        d=np.array([[1.,2.,-1.],[.5,-.3,.7]]);c=np.array([[2.,.4],[.4,1.]]);g=np.array([[2.,.2,.1],[.2,1.,.3],[.1,.3,1.5]])
        flat=d.reshape(-1,order='F');self.assertAlmostEqual(matrix_energy(d,c,g),float(flat@np.kron(g,c)@flat),places=12)
        self.assertGreaterEqual(matrix_energy(d,c,g),0.)
        with self.assertRaises(ValueError):matrix_energy(d,-c,g)

    def test_first_mismatch_prediction_is_still_natural_prefix_but_later_states_are_not(self):
        self.assertEqual(matching_prediction_frames([7,8,99],[7,9,99]),2)
        self.assertEqual(matching_prediction_frames([7,8,99],[99]),1)
        self.assertEqual(matching_prediction_frames([7,8,99],[7,8,99]),3)
        for bad in ([],[True],[262144]):
            with self.assertRaises(ValueError):matching_prediction_frames(bad,[7])

    def test_nonfinite_zero_rows_dimensions_and_budgets_rejected(self):
        for rows in ([],[np.eye(2)]*17,[np.zeros((2,2))],[np.ones((1,2))],[np.ones((65,2))],[np.full((2,2),np.nan)],[np.ones((2,513))],[np.ones((2,2)),np.ones((2,3))]):
            with self.assertRaises(ValueError):calibration_metrics(rows)
        with self.assertRaises(ValueError):calibration_metrics([np.eye(2)],True)
