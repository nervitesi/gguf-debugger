import math
import unittest
from gguf_debugger.response_interval import solve_response_interval


class ResponseIntervalTests(unittest.TestCase):
    def test_positive_negative_and_zero_slopes_have_exact_common_interior(self):
        response,g=solve_response_interval([2.,-1.,0.],[[4.,-5.,-1.],[3.,-4.,0.]])
        self.assertEqual(response,3.);self.assertEqual(g['lower_bound'],2.);self.assertEqual(g['upper_bound'],4.)
        self.assertEqual(g['constraint_count'],6);self.assertEqual(g['zero_slope_constraints'],2)

    def test_narrow_interval_uses_half_width_and_unbounded_uses_cushion(self):
        s,g=solve_response_interval([1.,-1.],[[2.,-2.5]])
        self.assertEqual(s,2.25)
        self.assertEqual(solve_response_interval([2.],[[4.]])[0],3.)
        self.assertIsNone(solve_response_interval([2.],[[4.]])[1]['upper_bound'])

    def test_infeasible_zero_slope_and_no_positive_interior_refuse(self):
        for slopes,rows in [([0.],[[1.]]),([1.,-1.],[[3.,-2.]]),([1.,-1.],[[2.,-2.]]),([-1.],[[1.]])]:
            with self.subTest(slopes=slopes),self.assertRaises(ValueError):solve_response_interval(slopes,rows)

    def test_every_returned_constraint_holds_independently(self):
        from fractions import Fraction
        slopes=[3.,-.5,0.,7.];rows=[[5.,-12.,0.,-3.],[8.,-9.,-1.,2.]]
        s,_=solve_response_interval(slopes,rows)
        for row in rows:
            for slope,requirement in zip(slopes,row):self.assertGreaterEqual(Fraction(slope)*Fraction(s),Fraction(requirement))

    def test_invalid_shapes_scalars_and_global_budget_refuse(self):
        for slopes,rows,cushion in [([],[[1.]],1.),([True],[[1.]],1.),([1.],[[True]],1.),([1.],[[1.,2.]],1.),([1.],[[math.nan]],1.),([math.inf],[[1.]],1.),([1.],[[1.]],True),([1.],[[1.]],0.),([1.],[[1.]]*49,1.)]:
            with self.assertRaises(ValueError):solve_response_interval(slopes,rows,cushion)
        with self.assertRaisesRegex(ValueError,'16M'):solve_response_interval([1.]*400001,[[1.]]*40)
