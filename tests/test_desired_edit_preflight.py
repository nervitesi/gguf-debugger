import unittest
import numpy as np
from experiments.desired_edit_preflight import bounds
from experiments.desired_edit_cohort import fresh_tasks,oracle
from experiments.audit_python_development import cpython


class DesiredEditPreflightTests(unittest.TestCase):
    def test_fresh84_references_include_two_independent_truncation_wordings(self):
        count=0;trunc=0
        for t in fresh_tasks():
            examples=t['examples']+t['stress_examples'];r=cpython({'evaluation':{'status':'unsupported','extracted_code':t['prefix']+t['reference']}},{**t,'examples':examples});self.assertEqual(r['status'],'pass');count+=len(r['examples']);trunc+=t['kind']=='trunc'
        self.assertEqual((count,trunc),(84,2))

    def test_interval_cushion_respects_all_competitors_and_refuses_conflict(self):
        r=bounds(np.array([0.,2.,-1.]),[np.array([1.,4.,-5.])],0);self.assertTrue(r['feasible']);self.assertEqual((r['lower'],r['upper'],r['selected_response']),(2.,5.,3.))
        for required in (np.array([1.,4.,-1.]),np.array([1.,4.,3.])):self.assertFalse(bounds(np.array([0.,2.,-1.]),[required],0)['feasible'])
        self.assertFalse(bounds(np.array([0.,1.,0.]),[np.array([1.,1.,.01])],0)['feasible'])
        self.assertEqual(bounds(np.array([0.,1.,1.]),[np.array([1.,2.,3.])],0)['selected_response'],4.)

    def test_unbounded_signed_integer_reference_oracles(self):
        for n in (-2**160-1,-53,0,53,2**160+1):
            for d in (-9,-1,1,9):
                self.assertEqual(oracle('trunc',[n,d]),(abs(n)//abs(d))*(1 if (n<0)==(d<0) else -1))
                self.assertEqual(oracle('ceil',[n,d]),-(-n//d))
        self.assertEqual(oracle('negative_floor',[0,-9]),47);self.assertEqual(oracle('positive_ceil',[0,-9]),-43)
