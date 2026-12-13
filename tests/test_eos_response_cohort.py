import unittest
from experiments.eos_response_cohort import fresh_tasks,oracle
from experiments.audit_full_response import semantic
from gguf_debugger.python_cases import evaluate_python_cases


class EOSResponseCohortTests(unittest.TestCase):
    def test_ten_distinct_full_body_tasks_with108_reference_cases(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),10);self.assertEqual(len({t['name'] for t in tasks}),10)
        self.assertEqual(sum(len(t['examples']) for t in tasks),80);self.assertEqual(sum(len(t['stress_examples']) for t in tasks),28)
        for t in tasks:
            self.assertTrue(t['prefix'].endswith('return'));self.assertTrue(t['prompt'].endswith(t['prefix']))
            self.assertNotIn('partial_expression',t);self.assertEqual(t['role'],'seventeenth_fresh_evaluation_never_fit')

    def test_every_reference_passes_ordinary_and_independent_large_integer_stress(self):
        for t in fresh_tasks():
            evaluation=evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])
            self.assertEqual(evaluation['status'],'pass',t['name'])
            independent=semantic({'evaluation':evaluation},t,True)
            self.assertEqual(independent['status'],'pass',t['name']);self.assertEqual(len(independent['examples']),len(t['stress_examples']))

    def test_exact_division_rounding_ties_clamp_and_boolean_types(self):
        self.assertEqual(oracle('trunc',[-7,3]),-2);self.assertEqual(oracle('floor',[-7,3]),-3);self.assertEqual(oracle('ceil',[7,-3]),-2)
        self.assertEqual(oracle('nearest',[-73,73]),73);self.assertEqual(oracle('nearest',[73,-73]),-73)
        self.assertEqual(oracle('clamp',[-99,-2,3]),-2);self.assertEqual(oracle('clamp',[99,-2,3]),3)
        self.assertIs(oracle('nonpositive',[0]),True);self.assertIs(oracle('window',[3,-2,3]),True)
        self.assertEqual(oracle('conditional',[0,-3]),137)
