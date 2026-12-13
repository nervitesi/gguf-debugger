import math,unittest
import numpy as np
from experiments.eos_row_rounding_diagnostic import decompose_rounding


class RoundingDiagnosticTests(unittest.TestCase):
    def test_signed_cancellation_and_unlisted_terms_conserve_measured_response(self):
        h=[1.,2.,-3.];old=[1.,1.,1.];delta=[.1,.2,.3];stored=np.asarray(np.array(old)+delta,dtype='<f2')
        r=decompose_rounding(h,old,delta,stored,top_k=1)
        actual=math.fsum(h[i]*(float(stored[i])-old[i]) for i in range(3))
        ideal=math.fsum(h[i]*delta[i] for i in range(3))
        self.assertAlmostEqual(actual,r['stored_delta_response'],places=14)
        self.assertAlmostEqual(actual-ideal,r['rounding_response'],places=14)
        self.assertAlmostEqual(r['rounding_response'],r['top_signed_sum']+r['unlisted_signed_sum'],places=14)
        self.assertAlmostEqual(r['rounding_response'],r['all_positive_rounding_sum']+r['all_negative_rounding_sum'],places=14)
        self.assertEqual(len(r['top_cells']),1)

    def test_invalid_or_nonfinite_width_rejected(self):
        for inputs in [([1.],[1.,2.],[0.],[1.]),([float('nan')],[1.],[0.],[1.]),([],[],[],[])]:
            with self.assertRaises(ValueError):decompose_rounding(*inputs)
        with self.assertRaises(ValueError):decompose_rounding([1.],[1.],[0.],[1.],top_k=True)
