import json
from pathlib import Path
import unittest
from experiments.readout_margin_cohort import fresh_tasks
from experiments.audit_full_response import semantic
from gguf_debugger.python_cases import evaluate_python_cases


class ReadoutMarginCohortTests(unittest.TestCase):
    def test_all88_references_independently_and_prompts_distinct_from_all13_seen_cohorts(self):
        root=Path(__file__).resolve().parents[1]
        old=json.loads((root/'experiments/coordinate-refresh-v95-protocol.json').read_text())
        previous=[t for group in old['groups'].values() for t in group]+old['evaluation']
        tasks=fresh_tasks();self.assertEqual(len(tasks),10)
        self.assertEqual(len({t['name'] for t in tasks}),10)
        self.assertFalse({t['name'] for t in tasks}&{t['name'] for t in previous})
        self.assertFalse({t['prompt'] for t in tasks}&{t['prompt'] for t in previous})
        count=0
        for t in tasks:
            self.assertEqual(t['role'],'fourteenth_fresh_evaluation_never_fit')
            record={'evaluation':evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])}
            self.assertTrue(record['evaluation']['passed'])
            for stress in (False,True):
                result=semantic(record,t,stress);self.assertEqual(result['status'],'pass',(t['name'],result))
                count+=len(result['examples'])
        self.assertEqual(count,88)
