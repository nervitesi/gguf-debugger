import math
import unittest
import numpy as np
from experiments.bounded_swiglu_algebra import fit_keys,SILU6,LIPSCHITZ
from experiments.swiglu_circuit_algebra import silu


class BoundedSwiGLUTests(unittest.TestCase):
    def test_source_constraints_rounding_and_pair_identity(self):
        h=np.eye(6);labels=np.zeros((6,2));labels[0,0]=1;labels[1,1]=1
        g,u,a,s=fit_keys(h,labels)
        self.assertEqual(g.shape,(4,6));self.assertTrue(np.array_equal(u[::2],u[1::2]))
        self.assertEqual(g.astype('<f2').astype(float).tobytes(),g.tobytes())
        net=a[:,::2]-a[:,1::2]
        self.assertLess(np.max(np.abs(net[:2]-np.eye(2))),.001)
        self.assertLess(np.max(np.abs(net[2:])),1e-5)
        self.assertEqual(s['rank'],6)

    def test_common_growth_saturates_instead_of_quadratic_amplification(self):
        f=np.array([1.,2.,10.,100.]);g=-16+22*f
        original=silu(g)*f/SILU6;paired=(silu(g)-silu(g-6))/SILU6
        self.assertAlmostEqual(float(paired[0]),1.)
        self.assertGreater(original[1],9.)
        self.assertTrue(np.all(paired<1.01));self.assertGreater(original[-1],10000.)

    def test_conditional_bound_including_negative_bias(self):
        g=np.linspace(-80,80,2001)
        for b in (-2.,-1.,0.,1.,2.):
            net=b/SILU6*(silu(g)-silu(g-6*b))
            self.assertLessEqual(float(np.max(np.abs(net))),6*LIPSCHITZ*b*b/SILU6+1e-10)
        self.assertAlmostEqual(6/SILU6,1+math.exp(-6))

    def test_disjoint_finite_source_labels_required(self):
        h=np.eye(4);l=np.zeros((4,2));l[0,0]=1;l[1,1]=1
        for invalid in (np.ones((4,2)),l*np.nan,np.zeros((4,2))):
            with self.assertRaises(ValueError):fit_keys(h,invalid)
        with self.assertRaises(ValueError):fit_keys(h*np.nan,l)
