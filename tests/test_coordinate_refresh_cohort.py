import json
from pathlib import Path
import unittest
from experiments.coordinate_refresh_cohort import fresh_tasks
from experiments.audit_full_response import semantic
from gguf_debugger.python_cases import evaluate_python_cases


class CoordinateRefreshCohortTests(unittest.TestCase):
    def test_all84_references_with_independent_CPython_and_new_prompts_not_old_evaluation(self):
        root=Path(__file__).resolve().parents[1]
        previous=json.loads((root/'experiments/later-branch-guard-v91-protocol.json').read_text())
        seen={t['prompt'] for tasks in previous['groups'].values() for t in tasks}|{t['prompt'] for t in previous['evaluation']}
        tasks=fresh_tasks();self.assertEqual(len(tasks),10);self.assertEqual(len({t['prompt'] for t in tasks}),10)
        self.assertFalse(seen&{t['prompt'] for t in tasks});count=0
        for t in tasks:
            self.assertEqual(t['role'],'thirteenth_fresh_evaluation_never_fit')
            record={'evaluation':evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])}
            for stress,examples in ((False,t['examples']),(True,t['stress_examples'])):
                if examples:
                    result=semantic(record,t,stress);self.assertEqual(result['status'],'pass');count+=len(result['examples'])
        self.assertEqual(count,84)
