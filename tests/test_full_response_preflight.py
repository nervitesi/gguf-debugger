import unittest
from experiments.full_response_preflight import retained_response

class FullResponsePreflightTests(unittest.TestCase):
    def test_old_scalar_is_kept_bitwise_instead_of_reselected_after_batch_reduction(self):
        value=2.001953710385105
        interval={'feasible':True,'lower':1.0019537103851057,'upper':64.,'selected_response':2.0019537103851057}
        self.assertEqual(retained_response(interval,value).hex(),value.hex())

    def test_retention_cannot_relax_a_new_competitor_or_boundary_constraint(self):
        for value in (1.,3.,0.,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):retained_response({'feasible':True,'lower':1.,'upper':3.},value)
        with self.assertRaises(ValueError):retained_response({'feasible':False,'lower':0.,'upper':None},2.)
        self.assertEqual(retained_response({'feasible':True,'lower':1.,'upper':None},2.),2.)
