import unittest
from experiments.circuit_fresh20 import fresh_tasks,check_authored_reference
from experiments.validate_bounded_swiglu import quality


class BoundedValidationCoverageTests(unittest.TestCase):
    def test_authored_shift_correctness_does_not_hide_independent_coverage_limit(self):
        t=next(t for t in fresh_tasks() if t['kind']=='bits');ev=check_authored_reference(t)
        q=quality({'evaluation':ev,'stop_reason':'eog'},t)
        self.assertEqual(q['flags'],['unknown']*8);self.assertEqual(q['stress_flags'],['unknown']*2)
        self.assertFalse(q['functional']);self.assertFalse(q['functional_and_EOG'])

    def test_complete_primary_and_uncovered_stress_stay_separate(self):
        t=next(t for t in fresh_tasks() if t['kind']=='list');ev=check_authored_reference(t)
        q=quality({'evaluation':ev,'stop_reason':'token_limit'},t)
        self.assertEqual(q['flags'],['pass']*8);self.assertEqual(q['stress_flags'],['unknown']*2)
        self.assertTrue(q['functional']);self.assertFalse(q['functional_and_EOG'])
