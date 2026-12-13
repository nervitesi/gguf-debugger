import unittest
from experiments.eos_matrix_cohort import fresh_tasks,oracle
from experiments.audit_full_response import semantic
from gguf_debugger.python_cases import evaluate_python_cases


class EOSMatrixCohortTests(unittest.TestCase):
    def test_fourteen_full_body_tasks_and140_case_references(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),14);self.assertEqual(len({t['name'] for t in tasks}),14)
        self.assertEqual(sum(len(t['examples']) for t in tasks),112);self.assertEqual(sum(len(t['stress_examples']) for t in tasks),28)
        for t in tasks:
            self.assertTrue(t['prefix'].endswith('return'));self.assertNotIn('partial_expression',t)
            result=evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])
            self.assertEqual(result['status'],'pass',t['name']);self.assertEqual(semantic({'evaluation':result},t,False)['status'],'pass',t['name'])
            if t['stress_examples']:self.assertEqual(semantic({'evaluation':result},t,True)['status'],'pass',t['name'])

    def test_boundary_types_negative_divisors_unicode_and_object_selection(self):
        self.assertEqual(oracle('ceil',[0,-67]),0);self.assertEqual(oracle('trunc',[-541,67]),-8);self.assertEqual(oracle('floor',[-541,67]),-9)
        self.assertIs(oracle('nonpositive',[0]),True);self.assertEqual(oracle('reverse_text',['àß中']),'中ßà')
        self.assertIs(oracle('last',[[False],True]),False);self.assertIs(oracle('choose',[False,1,False]),False)
