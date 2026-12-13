"""F16 readout predictions must stop being validated at the first differing input."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from research.e1.predictions import predict


@unittest.skipUnless(np is not None, 'Requires NumPy')
class TestReadoutPrediction(unittest.TestCase):
    def setUp(self):
        self.base = np.array([[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]], dtype='<f4')
        self.actual = self.base.copy()
        self.actual[:, 1] = [2., 2., 0.]
        self.actual[2, 0] = -9.
        self.actual[2, 2] = 9.

    def predict(self):
        return predict(self.base, np.eye(3), np.array([[2., 2., 0.]]), [1],
                       [1, 0, 0], self.actual, [1, 1, 2], [1, 0, 1])

    def test_first_mismatch_included_later_frames_excluded(self):
        r = self.predict()
        self.assertEqual((r['shared_inputs'], r['first_free_error']), (2, 1))
        self.assertEqual(r['actual_margin_at_error'], -1.)
        self.assertEqual(r['stored_vs_native_disagreements'], [])
        self.assertEqual(r['f64_vs_native_disagreements'], [1])
        self.assertEqual(r['f64_vs_stored_disagreements'], [1, 2])
        self.assertEqual(r['stored_desired_margin'], [1., -1., 1.])

    def test_non_target_drift_even_at_divergence(self):
        self.actual[1, 2] = -0.
        with self.assertRaisesRegex(ValueError, 'unedited'):
            self.predict()

    def test_full_match(self):
        r = predict(self.base, np.eye(3), np.zeros((1, 3)), [1], [0, 0, 0],
                    self.base.copy(), [0, 0, 0], [0, 0, 0])
        self.assertIsNone(r['first_free_error'])
        self.assertEqual(r['shared_inputs'], 3)
