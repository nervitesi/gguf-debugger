import unittest
import numpy as np
from experiments.eos_row_f16 import solve_once


class EOSRowF16Tests(unittest.TestCase):
    def solve(self,H,old,rhs,protected):
        return solve_once(H,old,rhs,np.array(protected,dtype=bool),rcond=1e-6,max_norm=10.,max_drift=.001,max_residual=1e-6)

    def test_independent_source_direction_leaves_protected_response_exact(self):
        d,w,e,r=self.solve([[1.,0.],[0.,1.]],[0.,0.],[0.,2.],[True,False])
        np.testing.assert_array_equal(w,[0.,2.]);self.assertTrue(r['source_linear_gates_pass']);np.testing.assert_array_equal(e,[0.,2.])

    def test_rank_deficient_compatible_duplicate_roles_preserved(self):
        H=[[1.,0.,0.],[1.,0.,0.],[0.,1.,0.]]
        d,w,e,r=self.solve(H,[0.]*3,[0.,0.,2.],[True,True,False])
        self.assertEqual(r['rank'],2);np.testing.assert_allclose(d,[0.,2.,0.],atol=1e-12);self.assertEqual(len(e),3)

    def test_contradictory_duplicate_rhs_rejected_by_residual_without_fallback(self):
        d,w,e,r=self.solve([[1.,0.],[1.,0.]],[0.,0.],[0.,2.],[True,False])
        self.assertFalse(r['checks']['F64_residual']);self.assertFalse(r['source_linear_gates_pass'])

    def test_F16_rounding_can_break_preservation_despite_exact_F64_constraints(self):
        # Delta=(1,-1/3) is orthogonal to protected=(1,3).
        # Large original row makes independent half rounding non-orthogonal.
        d,w,e,r=self.solve([[1.,3.],[1.,0.]],[100.,100.],[0.,1.],[True,False])
        self.assertLess(r['F64_residual_max_abs'],1e-6);self.assertGreater(r['stored_protected_drift_max_abs'],.001)
        self.assertFalse(r['checks']['stored_protected_drift'])

    def test_norm_bound_refuses_large_correction(self):
        d,w,e,r=self.solve([[1.,0.],[0.,.01]],[0.,0.],[0.,1.],[True,False])
        self.assertFalse(r['checks']['F64_delta_norm']);self.assertFalse(r['source_linear_gates_pass'])

    def test_shape_nonfinite_and_protected_nonzero_rhs_rejected(self):
        with self.assertRaises(ValueError):self.solve([[1.,0.],[0.,1.]],[0.,0.],[1.,2.],[True,False])
        with self.assertRaises(ValueError):self.solve([[float('nan'),0.],[0.,1.]],[0.,0.],[0.,2.],[True,False])
        with self.assertRaises(ValueError):self.solve([[1.,0.],[0.,1.]],[0.,0.],[0.,2.],[True])
