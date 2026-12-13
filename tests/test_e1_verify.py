"""Tamper checks for the standard-library public E1 reanalysis."""
from copy import deepcopy
import unittest

from research.e1 import verify as v


class TestPublicE1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.items, cls.docs, cls.free, cls.data = v.inputs()
        cls.report = cls.docs['analysis']
        cls.paths = cls.docs['paths']['variants']
        cls.tokens = {int(k): bytes.fromhex(x) for k, x in cls.data['observed_pieces_hex'].items()}
        cls.flags = v.path_flags(cls.items, cls.report, cls.paths, cls.tokens)

    def test_exact_signs_and_paraphrase_cancellation(self):
        rows = [dict(family='D', name_set=k, base=b, edit_TC=t)
                for k, b, t in [(1, 0, 1), (1, 1, 0), (2, 0, 1), (2, 0, 1)]]
        self.assertEqual(v.paired(rows, 'base')['p_value_one_sided'], 5/16)
        self.assertEqual(v.paired(rows, 'base', True),
                         dict(b=1, c=0, ties=1, p_value_one_sided=.5))

    def test_placebo_requires_same_seed_for_both_sides(self):
        left = dict(base=True, in_context=True, edit_T=False, edit_TC=False, placebo=[True, False])
        right = dict(left, placebo=[False, True])
        pair = v.pair_record(self.items['D0P1-trunc'], left, right)
        self.assertFalse(pair['placebo_any_seed'])

    def test_lost_control_far_from_a_fixed_target_is_counted(self):
        stats = v.decisions(self.items, self.flags, self.report, self.plan['constants'])
        self.assertEqual(stats['verdict'], 'control_regression')
        self.assertEqual(len(stats['changes']['edit_TC']['broken']), 4)
        bad = deepcopy(self.report)
        bad['verdict']['edit_TC_controls_broken'] = 0
        with self.assertRaisesRegex(ValueError, 'Losses'):
            v.decisions(self.items, self.flags, bad, self.plan['constants'])

    def test_fork_winner_without_access_to_prefix(self):
        counts = v.branches(self.items, self.paths)['T/edit_TC']
        self.assertEqual((counts['both_fork_winners'], counts['both_reach_fork']), (12, 0))
        bad = deepcopy(self.paths)
        bad['T0P1-tie_second']['arms']['edit_TC']['first_error'] = None
        with self.assertRaisesRegex(ValueError, 'first error'):
            v.path_flags(self.items, self.report, bad, self.tokens)

    def test_wrong_fold_or_boolean_must_fail(self):
        for label in ('fold', 'status'):
            bad = deepcopy(self.report)
            row = bad['variants']['D0P1-trunc']
            if label == 'fold':
                row['evaluated_by_fit_on'] = row['half']
            else:
                row['reference_path_greedy']['base'] = int(row['reference_path_greedy']['base'])
            with self.assertRaisesRegex(ValueError, label):
                v.path_flags(self.items, bad, self.paths, self.tokens)

    def test_tampered_program_text_or_cost(self):
        for field in ('completion', 'work', 'assessment', 'comparison', 'stop'):
            row = deepcopy(self.docs['free/in_context']['rows'][0])
            row[field] = 'different'
            key = row['id']
            with self.assertRaises(ValueError, msg=field):
                v.evaluate_free(self.items[key], row, 'in_context', self.tokens,
                                self.paths[key]['arms']['in_context'])

    def test_shift_sum_and_missing_loss(self):
        data = deepcopy(self.data)
        rec = data['lost']['T0P1-tie_second']
        rec['signed_by_source'][0] += .01
        with self.assertRaisesRegex(ValueError, 'accounting'):
            v.explain(self.flags, self.paths, data)
        del data['lost']['T0P1-tie_second']
        with self.assertRaisesRegex(ValueError, 'inventory'):
            v.explain(self.flags, self.paths, data)

    def test_summary_is_reproduced_offline(self):
        v.equal(v.compute(), v.read(v.HERE / 'summary.json'), 'Public summary')
