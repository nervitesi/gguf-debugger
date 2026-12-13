from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from experiments.response_guard_cohort import development_tasks
from experiments.tail_decision_study import renamed,diagnostic_examples,exact_body_boundary,checked_function,run,DIAGNOSTIC_VALUES
from gguf_debugger.python_cases import evaluate_python_cases


class TailDecisionStudyTests(unittest.TestCase):
    def tasks(self):return [t for t in development_tasks() if t['kind'] in ('nonpositive','magnitude')]

    def test_rename_only_both_function_identifiers_leaves_reference_and_examples_unchanged(self):
        for t in self.tasks():
            original=deepcopy(t)
            for condition in ('remove_numeric_suffix','alternate_numeric_suffix','neutral_name'):
                n=renamed(t,condition)
                self.assertNotEqual(n['name'],t['name']);self.assertEqual(n['prompt'].count(n['name']),2)
                self.assertEqual(n['prompt'].replace(n['name'],t['name']),t['prompt'])
                for key in ('arguments','examples','partial_expression','suffix','reference'):self.assertEqual(n[key],t[key])
                if condition=='alternate_numeric_suffix':self.assertTrue(n['name'].endswith('_u207'))
            self.assertEqual(t,original)

    def test_strict_original_task_identity_and_known_conditions_required(self):
        t=self.tasks()[0];bad=deepcopy(t);bad['name']='other'
        with self.assertRaises(ValueError):renamed(bad,'neutral_name')
        with self.assertRaises(ValueError):renamed(t,'unknown')
        bad=deepcopy(t);bad['prompt']=bad['prompt'].replace(t['name'],'x',1)
        with self.assertRaises(ValueError):renamed(bad,'neutral_name')

    def test_boundary_requires_complete_correct_body_at_exact_existing_token_boundary(self):
        tokens=[{'token_id':i,'piece_bytes':list(piece),'is_eog':False} for i,piece in enumerate((b' <=',b' ',b'0',b' or'))]
        self.assertEqual(exact_body_boundary(tokens,' <= 0'),(3,[0,1,2]))
        for text in (' <= 0 o',' <= 1',''):
            with self.assertRaises(ValueError):exact_body_boundary(tokens,text)
        tokens[2]['is_eog']=True
        with self.assertRaises(ValueError):exact_body_boundary(tokens,' <= 0')

    def test_authored_correct_bodies_pass_all_primary_and_diagnostic_cases_independently(self):
        self.assertEqual(len(DIAGNOSTIC_VALUES),17)
        self.assertTrue({-207,-103,0,103,207}.issubset(DIAGNOSTIC_VALUES))
        for t in self.tasks():
            t={**t,'stress_examples':diagnostic_examples(t)}
            rec={'completion':t['suffix'],'evaluation':evaluate_python_cases(t['prefix']+t['partial_expression'],t['suffix'],t['name'],t['arguments'],t['examples'])}
            r=checked_function(rec,t);self.assertEqual(r['primary_independent']['status'],'pass');self.assertEqual(r['diagnostic_independent']['status'],'pass')
            self.assertEqual(len(r['diagnostic_independent']['examples']),17)

    def test_harmful_tails_fail_semantics_without_calling_a_text_counterfactual_native_success(self):
        for t in self.tasks():
            t={**t,'stress_examples':diagnostic_examples(t)};text=t['suffix']+(' or value >= 103' if t['kind']=='nonpositive' else ' if value >= 0 else 0')
            r=checked_function({'completion':text,'evaluation':evaluate_python_cases(t['prefix']+t['partial_expression'],text,t['name'],t['arguments'],t['examples'])},t)
            self.assertEqual(r['primary_independent']['status'],'logic_failure');self.assertEqual(r['diagnostic_independent']['status'],'logic_failure')

    def test_attempt_and_results_refuse_implicit_native_restart(self):
        for name in ('attempt.json','results.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/name).write_text('{}')
                with mock.patch('experiments.tail_decision_study.verify'),mock.patch('experiments.tail_decision_study.native',side_effect=AssertionError('must not infer')):
                    with self.assertRaisesRegex(ValueError,'restart'):run(p)
