import copy
import tempfile
from pathlib import Path
import unittest
from experiments.circuit_fresh19 import fresh_tasks,oracle
from experiments.freeze_circuit_fresh19 import disjoint,observed_inventory,audit_inventory
from experiments.audit_full_response import semantic
from gguf_debugger.python_cases import evaluate_python_cases


class CircuitFresh19Tests(unittest.TestCase):
    def test_all_authored_primary_and_stress_oracles_match_two_evaluators(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),14);self.assertEqual(len({t['prompt'] for t in tasks}),14)
        for task in tasks:
            with self.subTest(task=task['name']):
                ev=evaluate_python_cases(task['prefix'],task['reference'],task['name'],task['arguments'],task['examples'])
                self.assertEqual(ev['status'],'pass');self.assertEqual(semantic({'evaluation':ev},task,False)['status'],'pass')
                if task['stress_examples']:self.assertEqual(semantic({'evaluation':ev},task,True)['status'],'pass')

    def test_exact_integer_and_tie_oracles(self):
        big=2**137+391
        self.assertEqual(oracle('trunc',[big,-71,19]),-((big+19)//71))
        self.assertEqual(oracle('nearest',[-9,9,0]),-9)
        self.assertFalse(oracle('window',[-23,-23,41]));self.assertTrue(oracle('window',[41,-23,41]))

    def test_tokenized_novelty_and_duplicate_guards(self):
        tasks=[{'name':'a','prompt_token_ids':[1,2]},{'name':'b','prompt_token_ids':[1,3]}]
        disjoint(tasks,[[8,9]])
        with self.assertRaises(ValueError):disjoint(tasks,[[1,2]])
        with self.assertRaises(ValueError):disjoint([tasks[0],copy.deepcopy(tasks[0])],[])

    def test_header_inventory_counts_failed_runs_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'failed.jsonl';path.write_text('{"event":"run","prompt_token_ids":[3,4]}\n{"status":"failed"}\n')
            records,seen=observed_inventory([path]);self.assertEqual(seen,[(3,4)]);self.assertEqual(audit_inventory(records),seen)
            path.write_text('{"event":"run","prompt_token_ids":[3,5]}\n')
            with self.assertRaises(AssertionError):audit_inventory(records)


if __name__=='__main__':unittest.main()
