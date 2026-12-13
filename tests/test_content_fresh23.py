import unittest
from experiments.content_fresh23 import fresh_tasks,oracle
from experiments.circuit_fresh20 import check_authored_reference


class ContentFresh23Tests(unittest.TestCase):
    def test_all_authored_references_match_independent_primary_and_stress_oracles(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),16)
        for task in tasks:
            with self.subTest(task=task['name']):check_authored_reference(task)
        self.assertEqual(sum(len(t['examples']) for t in tasks),128)
        self.assertEqual(sum(len(t['stress_examples']) for t in tasks),32)

    def test_stop_continue_prefix_and_suffix_are_not_generated_content(self):
        tasks=fresh_tasks()
        self.assertEqual([sum(t['condition']==s for t in tasks) for s in ('full_return','conditioned_stop','conditioned_continue')],[12,2,2])
        for t in tasks:
            self.assertEqual(t['evaluation_prefix']+t['expected_suffix'],t['prefix']+t['reference'])
            if t['condition']=='conditioned_stop':self.assertEqual(t['expected_suffix'],'')
            if t['condition']=='conditioned_continue':self.assertEqual(t['expected_suffix'],'+fee')

    def test_signed_division_zero_exact_ties_and_result_types(self):
        self.assertEqual(oracle('trunc_sum',[-17,0,6]),-2)
        self.assertEqual(oracle('floor_difference',[-17,0,6]),-3)
        self.assertEqual(oracle('ceil_product',[-17,1,6]),-2)
        self.assertEqual(oracle('ceil',[17,-6]),-2)
        self.assertEqual(oracle('trunc_shift',[-18,-6,1]),4)
        self.assertEqual(oracle('wrap',[-17,0,6]),1)
        self.assertEqual(oracle('even',[-1]),-2)
        self.assertIs(type(oracle('opposites',[-1,1])),bool)
        self.assertIs(type(oracle('count',[0,0,0])),int)
