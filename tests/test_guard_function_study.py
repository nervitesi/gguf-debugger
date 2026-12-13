from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from experiments.response_guard_cohort import development_tasks
from experiments.guard_function_study import conditioned_prefix,independent,confusion,run
from gguf_debugger.python_cases import evaluate_python_cases


class GuardFunctionStudyTests(unittest.TestCase):
    def record(self,t,completion):
        return {'evaluation':evaluate_python_cases(conditioned_prefix(t),completion,t['name'],t['arguments'],t['examples'])}

    def test_all8_original_refs_complete_partial_prefix_and_all48_cases_pass_independent(self):
        tasks=development_tasks();self.assertEqual(len(tasks),8);count=0
        for t in tasks:
            r=self.record(t,t['suffix']);self.assertTrue(r['evaluation']['passed'])
            checked=independent(r,t);self.assertEqual(checked['status'],'pass');count+=len(checked['examples'])
            self.assertEqual(r['evaluation']['extracted_code'],t['prefix']+t['reference'])
        self.assertEqual(count,48)

    def test_matching_next_operator_does_not_prove_the_full_function_correct(self):
        t=next(t for t in development_tasks() if t['kind']=='negative')
        r=self.record(t,' < 1');checked=independent(r,t);self.assertEqual(checked['status'],'logic_failure')
        decision=confusion(True,checked);self.assertTrue(decision['matching_next_token_but_function_failed']);self.assertFalse(decision['whole_function_passed_all_examples'])

    def test_different_next_operator_can_be_a_correct_integer_alternative(self):
        t=next(t for t in development_tasks() if t['kind']=='nonpositive')
        # Authored suffix is <=0. Integer value<1 has a different first
        # operator but exactly the same predicate for every integer.
        r=self.record(t,' < 1');checked=independent(r,t);self.assertEqual(checked['status'],'pass')
        self.assertTrue(confusion(False,checked)['different_next_token_but_function_passed'])

    def test_unknown_not_failed_and_invalid_prefix_identity_rejected(self):
        r=confusion(True,{'status':'uncovered_by_independent_subset'});self.assertTrue(r['unknown_function_result']);self.assertFalse(r['matching_next_token_but_function_failed'])
        t=deepcopy(development_tasks()[0]);t['reference']='other'
        with self.assertRaises(ValueError):conditioned_prefix(t)
        t=deepcopy(development_tasks()[0]);t['prompt']='other'
        with self.assertRaises(ValueError):conditioned_prefix(t)

    def test_attempt_or_results_prevent_restarting_native_work(self):
        for name in ('attempt.json','results.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/name).write_text('{}')
                with mock.patch('experiments.guard_function_study.verify'),mock.patch('experiments.guard_function_study.free_record',side_effect=AssertionError('must not infer')):
                    with self.assertRaisesRegex(ValueError,'restart'):run(p)
