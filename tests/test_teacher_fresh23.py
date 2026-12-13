import unittest
from experiments.teacher_fresh23 import costs,success_kind


class IndependentFresh23CriteriaTests(unittest.TestCase):
    def test_exact_EOG_does_not_forward_an_unneeded_final_token(self):
        self.assertEqual(costs(70,64,1),{'forward_input_tokens':70,'decode_calls':2})
        self.assertEqual(costs(70,64,64),{'forward_input_tokens':133,'decode_calls':65})
        with self.assertRaises(ValueError):costs(True,64,1)

    def test_termination_only_and_provided_success_are_not_semantic_gains(self):
        r=success_kind('full_return',['pass']*10,['pass']*10,False,True)
        self.assertTrue(r['termination_only_gain']);self.assertFalse(r['full_semantic_complete_gain'])
        r=success_kind('conditioned_continue',['fail']*10,['pass']*10,True,True);self.assertFalse(r['full_semantic_complete_gain'])

    def test_known_error_repaired_with_all_stress_and_EOG_is_required(self):
        old=['pass']*9+['fail'];new=['pass']*10
        self.assertTrue(success_kind('full_return',old,new,True,True)['full_semantic_complete_gain'])
        self.assertFalse(success_kind('full_return',old,new,True,False)['full_semantic_complete_gain'])
        self.assertFalse(success_kind('full_return',['unknown']*10,new,True,True)['full_semantic_complete_gain'])
        self.assertTrue(success_kind('full_return',new,old,True,True)['full_complete_loss'])
