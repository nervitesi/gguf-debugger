import unittest
from collections import Counter
from experiments.readout_fresh21 import fresh_tasks,oracle
from experiments.circuit_fresh20 import check_authored_reference


class Fresh21Tests(unittest.TestCase):
    def test_all_full_and_conditioned_references_exact_oracles(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),16)
        self.assertEqual(Counter(t['condition'] for t in tasks),{'full_return':12,'conditioned_stop':2,'conditioned_continue':2})
        self.assertEqual(sum(len(t['examples'])+len(t['stress_examples']) for t in tasks),160)
        for t in tasks:
            with self.subTest(task=t['name']):
                self.assertEqual(check_authored_reference(t)['status'],'pass')
                self.assertEqual(t['reference'],t['partial_expression']+t['expected_suffix'])
                self.assertTrue(t['prompt'].endswith(t['prefix']+t['partial_expression']))

    def test_ties_types_large_integers_and_continuation_need(self):
        big=2**139+283
        self.assertEqual(oracle('nearest',[big,-big]),-big)
        self.assertIs(oracle('default',[0,False]),False)
        self.assertEqual(oracle('steps',[-big,71]),(big+70)//71)
        self.assertNotEqual(oracle('magnitude',[-3]),oracle('magnitude_bias',[-3,7]))
        self.assertNotEqual(oracle('clamp',[-3]),oracle('clamp_bias',[-3,7]))

    def test_conditioned_completions_use_provided_expression_in_evaluator(self):
        from gguf_debugger.python_cases import evaluate_python_cases
        for t in fresh_tasks():
            if not t['partial_expression']:continue
            r=evaluate_python_cases(t['evaluation_prefix'],t['expected_suffix'],t['name'],t['arguments'],t['examples'])
            self.assertEqual(r['status'],'pass')
