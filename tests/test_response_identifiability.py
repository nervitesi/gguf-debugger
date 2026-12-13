import math
import sys
import unittest
from unittest import mock
from gguf_debugger.response_identifiability import response_identifiability


class ResponseIdentifiabilityTests(unittest.TestCase):
    def test_euclidean_query_and_coordinate_extrema_have_known_values(self):
        r=response_identifiability([[1.,0.]],[1.],[1.,0.],relative_slack=.25,query=[0.,2.])
        self.assertEqual((r['numerical_rank'],r['nullity']),(1,1));self.assertEqual(r['objective_budget'],1.25)
        self.assertAlmostEqual(r['query']['interval'][0],-1.);self.assertAlmostEqual(r['query']['interval'][1],1.)
        cell=r['top_coordinates'][0];self.assertEqual(cell['index'],1);self.assertEqual(cell['interval'],[-.5,.5])
        self.assertFalse(r['query']['retained_system_identifies_query'])

    def test_calibration_metric_extrema_match_independent_quadratic_algebra(self):
        r=response_identifiability([[1.,0.]],[1.],[1.,-.5],[[1.,1.]],2.,.5,[0.,1.])
        self.assertAlmostEqual(r['minimum_metric_objective'],1.5);self.assertAlmostEqual(r['query']['half_width'],math.sqrt(.375))
        for v in r['query']['interval']:self.assertAlmostEqual(2+2*v+2*v*v,2.25)
        self.assertLessEqual(max(w['equality_residual'] for w in r['query']['endpoint_certificates']),1e-6)

    def test_recorded_state_query_is_identified_even_with_free_coordinates(self):
        r=response_identifiability([[1.,0.],[2.,0.]],[1.,2.],[1.,0.],query=[3.,0.])
        self.assertEqual(r['nullity'],1);self.assertTrue(r['query']['retained_system_identifies_query']);self.assertAlmostEqual(r['query']['minimum_response'],3.)
        self.assertLess(r['query']['half_width'],1e-10)

    def test_full_rank_has_no_alternatives_despite_extra_metric_budget(self):
        r=response_identifiability([[1.,0.],[0.,1.]],[1.,2.],[1.,2.],relative_slack=1.,query=[1.,-1.])
        self.assertEqual(r['nullity'],0);self.assertTrue(r['retained_system_identifies_entire_response']);self.assertEqual(r['query']['interval'],[-1.,-1.])
        self.assertTrue(all(v['half_width']==0 for v in r['top_coordinates']))

    def test_zero_budget_does_not_masquerade_as_data_identification(self):
        r=response_identifiability([[0.,0.]],[0.],[0.,0.],query=[1.,0.])
        self.assertEqual(r['numerical_rank'],0);self.assertIsNone(r['retained_condition_number'])
        self.assertTrue(r['query']['interval_zero_due_to_budget']);self.assertFalse(r['query']['retained_system_identifies_query'])
        z=response_identifiability([[1.,0.]],[1.],[1.,0.],query=[0.,0.]);self.assertTrue(z['query']['zero_query'])

    def test_incompatible_and_nonminimum_recorded_responses_refuse(self):
        with self.assertRaisesRegex(ValueError,'Incompatible'):response_identifiability([[1.,0.],[1.,0.]],[1.,2.],[1.,0.])
        with self.assertRaisesRegex(ValueError,'minimum'):response_identifiability([[1.,0.]],[1.],[1.,2.])

    def test_bounds_finite_shapes_and_optional_dependency(self):
        for kw in ({'relative_slack':-1.},{'relative_slack':True},{'relative_slack':1.01},{'strength':1001.},{'query':[1.]},{'top_k':True},{'calibration':[[0.,0.]]},{'calibration':[[1.,0.]]*17}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):response_identifiability([[1.,0.]],[1.],[1.,0.],**kw)
        with self.assertRaises(ValueError):response_identifiability([[1.]*513],[1.],[1.]*513)
        with self.assertRaises(ValueError):response_identifiability([[True,0.]],[1.],[1.,0.])
        with self.assertRaises(ValueError):response_identifiability([[1.,0.]],[1.],[math.nan,0.])
        with mock.patch.dict(sys.modules,{'numpy':None}):
            with self.assertRaisesRegex(ValueError,'optional NumPy'):response_identifiability([[1.]],[1.],[1.])

    def test512_coordinates86_constraints_and_diagonal_calibration_have_exact_radius(self):
        a=[[float(i==j) for j in range(512)] for i in range(86)];b=[(i%5)/5 for i in range(86)];solution=b+[0.]*426
        cal=[[float(j==86+i) for j in range(512)] for i in range(16)];query=[float(j==86) for j in range(512)]
        r=response_identifiability(a,b,solution,cal,1000.,.05,query)
        self.assertEqual((r['numerical_rank'],r['nullity']),(86,426))
        expected=math.sqrt(.05*sum(v*v for v in b)/(1+1000/16))
        self.assertAlmostEqual(r['query']['half_width'],expected)
        self.assertTrue(all(v['index']>=102 for v in r['top_coordinates']))
