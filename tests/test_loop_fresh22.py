import unittest
from experiments.loop_fresh22 import fresh_tasks,oracle
from experiments.circuit_fresh20 import check_authored_reference


class LoopFresh22Tests(unittest.TestCase):
    def test_all_authored_primary_and_stress_references_match_independent_oracles(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),16)
        self.assertEqual(sum(len(t['examples']) for t in tasks),128);self.assertEqual(sum(len(t['stress_examples']) for t in tasks),32)
        for t in tasks:check_authored_reference(t)

    def test_ties_negative_divisors_singletons_and_closed_endpoints(self):
        self.assertEqual(oracle('multiple',[-5,2]),-6);self.assertEqual(oracle('multiple',[5,2]),6)
        self.assertEqual(oracle('remainder',[-7,-3]),-1);self.assertEqual(oracle('floor_square',[-7,3]),9)
        self.assertEqual(oracle('edge',[[7]]),14);self.assertEqual(oracle('overlap',[0,3,3,9]),1)
        self.assertIs(oracle('between',[1,1,-1]),False)

    def test_conditioned_prefixes_require_both_stop_and_continue(self):
        tasks=fresh_tasks()
        self.assertEqual([t['condition'] for t in tasks].count('full_return'),12)
        self.assertEqual([t['condition'] for t in tasks].count('conditioned_stop'),2)
        self.assertEqual([t['condition'] for t in tasks].count('conditioned_continue'),2)
        for t in tasks:
            self.assertEqual(t['evaluation_prefix'],t['prefix']+t['partial_expression'])
            self.assertEqual(t['reference'],t['partial_expression']+t['expected_suffix'])
