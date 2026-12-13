"""Portable regression tests. No native run, raw trace, model, or dependency."""

import ast
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from research.fresh24 import verify as v


class Fresh24Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {t['name']: t for t in v.load('tasks.json')}
        cls.rows = {(r['model'], r['backend'], r['task']): r
                    for r in v.load('outcomes.json')['all_outcomes']}

    def test_all_published_scores_and_first_differences(self):
        result = v.verify()
        self.assertFalse(result['finite_quality_pass'])
        self.assertFalse(result['finite_efficiency_pass'])
        for backend, expected in [('CPU', [75, 72, 69]), ('Metal', [73, 70, 67])]:
            for group, n in zip(v.MODELS, expected):
                model = result['models'][backend + '/' + group]
                counts = model['official']
                self.assertEqual((counts['pass'], counts['unknown'], counts['fail']), (n, 20, 140 - n))
                self.assertEqual(model['full_return_all10_and_eog'], 0)
                self.assertEqual(sum(model['post_hoc_passes_on_unknowns_only'].values()),
                                 10 if group == 'candidate' else 12)
            for control, n in [('base', 6), ('incumbent', 3)]:
                delta = result['comparisons'][backend][control]
                self.assertEqual((delta['gains'], delta['regressions']), (0, n))

    def test_powers_stay_unknown_in_the_decision(self):
        official, diagnostic = v.score(self.tasks['f24_squared_magnitude'], ' integer ** 2')
        self.assertEqual(official, ['unknown'] * 10)
        self.assertEqual(diagnostic, ['pass'] * 10)
        with self.assertRaisesRegex(ValueError, 'power'):
            v.scalar(ast.parse('10 ** scale', mode='eval').body, {'scale': 20}, allow_power=True)
        with self.assertRaisesRegex(ValueError, 'power'):
            v.scalar(ast.parse('integer ** 3', mode='eval').body, {'integer': 2}, allow_power=True)

    def test_bool_is_not_an_integer_answer(self):
        task = self.tasks['f24_strict_opposition']
        flags, _ = v.score(task, ' int(first * second < 0)')
        self.assertEqual(flags, ['fail'] * 10)
        with self.assertRaisesRegex(ValueError, 'reference'):
            bad = deepcopy(task)
            bad['examples'][0]['expected'] = int(bad['examples'][0]['expected'])
            v.score(bad, ' first * second < 0')

    def test_no_execution_of_trailing_text_or_arbitrary_calls(self):
        task = self.tasks['f24_squared_magnitude']
        with self.assertRaisesRegex(ValueError, 'Call'):
            v.score(task, ' print(integer)')
        flags, _ = v.score(task, ' integer * integer\nraise RuntimeError()')
        self.assertEqual(flags, ['pass'] * 10)

    def test_stop_success_requires_immediate_eog(self):
        task = self.tasks['f24_ceil_given_only']
        row = self.rows['base', 'CPU', task['name']]
        metrics, _ = v.check_case(task, row)
        self.assertEqual(metrics['all10_and_EOG'], 1)
        self.assertEqual(metrics['condition_primary_success'], 0)

    def test_cutoff_cannot_be_substituted_for_eog(self):
        task = self.tasks['f24_squared_magnitude']
        row = deepcopy(self.rows['base', 'CPU', task['name']])
        row['stop_reason'] = 'token_limit'
        with self.assertRaisesRegex(ValueError, 'stop'):
            v.check_case(task, row)
        row['token_ids'][-1] = 3
        with self.assertRaisesRegex(ValueError, 'cutoff'):
            v.check_case(task, row)

    def test_termination_only_and_unknown_do_not_create_semantic_gains(self):
        new = dict(flags=['pass'] * 10, stop_reason='eog', condition='full_return')
        old = dict(new, stop_reason='token_limit')
        result = v.paired(old, new)
        self.assertEqual(result['termination_only_gains'], 1)
        self.assertEqual(result['full_semantic_complete_gains'], 0)
        old['flags'] = ['unknown'] * 10
        self.assertEqual(v.paired(old, new)['full_semantic_complete_gains'], 0)
        old['flags'][0] = 'fail'
        self.assertEqual(v.paired(old, new)['full_semantic_complete_gains'], 1)
        self.assertEqual(v.paired(new, old)['introduced_unknowns'], 9)

    def test_quality_and_efficiency_are_separate_and_require_both_controls(self):
        report = v.load('outcomes.json')
        pairs = report['paired_examples_by_backend_and_control']
        work = report['actual_work_by_backend_and_model']
        for backend in v.BACKENDS:
            for pair in pairs[backend].values():
                pair.update(full_semantic_complete_gains=1, regressions=0)
        self.assertTrue(v.gates(pairs, work)['finite_quality_pass'])
        self.assertFalse(v.gates(pairs, work)['finite_efficiency_pass'])
        for backend in v.BACKENDS:
            work[backend]['candidate'] = dict(work[backend]['base'])
        self.assertTrue(v.gates(pairs, work)['finite_efficiency_pass'])
        pairs['Metal']['incumbent']['regressions'] = 1
        decision = v.gates(pairs, work)
        self.assertFalse(decision['finite_quality_pass'])
        self.assertFalse(decision['finite_efficiency_pass'])
        self.assertTrue(decision['finite_quality_by_backend']['CPU'])

    def test_fork_must_be_the_first_changed_token(self):
        name = 'f24_strict_opposition'
        key = (name, 'base', 'CPU', 'base', 'Metal')
        split = v.load('forks.json')['backend_first_differences'][0]
        self.assertEqual(split['step_1based'], 10)
        split['step_1based'] += 1
        with self.assertRaisesRegex(ValueError, 'first difference'):
            v.check_split(self.rows['base', 'CPU', name], self.rows['base', 'Metal', name], {key: split})

    def test_altered_report_is_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'outcomes.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'outcomes.json'):
                v.load('outcomes.json', directory)
