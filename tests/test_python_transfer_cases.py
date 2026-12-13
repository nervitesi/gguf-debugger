import json
from pathlib import Path
import unittest

from experiments.python_transfer_study import TASKS,oracle
from gguf_debugger.python_cases import evaluate_python_cases


class PythonTransferCasesTests(unittest.TestCase):
    def test_predeclared_references_pass_independent_edge_oracles(self):
        for task in TASKS:
            prefix='def '+task['name']+'('+', '.join(task['arguments'])+'):\n    return'
            examples=[{'arguments':v,'expected':oracle(task['name'],v)} for v in task['inputs']]
            self.assertTrue(evaluate_python_cases(prefix,task['reference'],task['name'],task['arguments'],examples)['passed'],task['name'])
        self.assertEqual(oracle('floor_div_signed',[5,-2]),-3)
        self.assertEqual(oracle('trunc_div_signed',[5,-2]),-2)
        self.assertEqual(oracle('ceiling_quotient',[5,-2]),-2)
        self.assertEqual(oracle('nearest_zero',[-4,4]),-4)

    def test_expanded_subset_preserves_published_v65_edge_evaluations(self):
        root=Path(__file__).resolve().parents[1];r=json.loads((root/'experiments/python-repair-v65-results.json').read_text())
        tasks={t['name']:t for t in r['edge_baseline']['protocol']['tasks']}
        for record in r['edge_baseline']['records']+r['native_validation']['edge']:
            task=tasks[record['task']]
            current=evaluate_python_cases(task['prefix'],record['completion'],task['name'],task['arguments'],task['examples'])
            self.assertEqual(current,record['evaluation'])
