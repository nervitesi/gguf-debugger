import unittest
import numpy as np
from experiments.swiglu_circuit_algebra import silu,fit_keys,restrict_interval


class SwiGLUCircuitAlgebraTests(unittest.TestCase):
    def test_saturating_nonlinearity_is_finite_at_extremes(self):
        result=silu(np.array([-1e4,-16.,0.,6.,1e4]));self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result[0],0.);self.assertEqual(result[-1],1e4);self.assertEqual(result[2],0.)

    def test_closed_form_keys_activate_only_labeled_source_rows(self):
        h=np.eye(8);labels=np.zeros((8,2));labels[0:2,0]=1;labels[2:4,1]=1
        g,u,a,stats=fit_keys(h,labels)
        self.assertEqual(g.shape,(2,8));self.assertEqual(u.shape,(2,8));self.assertEqual(stats['rank'],8)
        self.assertLess(float(np.max(np.abs(a-labels))),.001)
        self.assertEqual(float(np.max(np.abs(a[4:]))),0.)
        labels[0,1]=1
        with self.assertRaises(ValueError):fit_keys(h,labels)

    def test_scale_interval_handles_both_bounds_and_impossibility(self):
        lo,hi=restrict_interval(np.array([-2.,5.]),np.array([2.,-1.]),1.,0.,32.)
        self.assertEqual((lo,hi),(1.5,4.))
        with self.assertRaises(ValueError):restrict_interval(np.array([0.]),np.array([0.]),1.,lo,hi)
        with self.assertRaises(ValueError):restrict_interval(np.array([-10.]),np.array([-1.]),1.,0.,32.)
        with self.assertRaises(ValueError):restrict_interval(np.array([np.nan]),np.ones(1),1.,0.,32.)


if __name__=='__main__':unittest.main()
