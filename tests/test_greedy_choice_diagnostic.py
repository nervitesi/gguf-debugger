import unittest
import numpy as np
from experiments.greedy_choice_diagnostic import first_choice, selected


class GreedyChoiceDiagnosticTests(unittest.TestCase):
    def test_first_fork_includes_current_shared_input_excludes_later_rows(self):
        before = np.array([[5., 0., 0.], [2., 1.9, 0.], [0., 0., 4.]])
        after = np.array([[4., 0., 0.], [1., 3., 0.], [8., 0., 0.]])
        r = first_choice([0, 0, 2], [0, 1, 0], before, after)
        self.assertEqual(r['first_fork_frame'], 1)
        self.assertEqual(r['common_emitted_tokens'], 1)
        self.assertAlmostEqual(r['pair_gap_change'], 2.1)
        self.assertFalse(r['later_prediction_rows_comparable_on_same_input'])
        self.assertFalse(r['semantic_error_location_or_weight_cause_proven'])

    def test_prefill_fork(self):
        r = first_choice([0], [1], [[2., 1.]], [[1., 2.]])
        self.assertEqual(r['first_fork_frame'], 0)
        self.assertEqual(r['after_token_rank_in_before_strict'], 2)

    def test_identical_tokens_can_have_changed_logits(self):
        r = first_choice([1], [1], [[0., 2.]], [[-2., 7.]])
        self.assertEqual(r['status'], 'identical_observed_tokens')
        self.assertIsNone(r['first_fork_frame'])

    def test_prefix_exhaustion_is_not_a_fork(self):
        r = first_choice([0], [0, 1], [[2., 0.]], [[3., 1.], [1., 3.]])
        self.assertEqual(r['status'], 'prefix_only_length_difference')

    def test_lowest_token_id_wins_exact_tie(self):
        r = first_choice([0], [1], [[1., 1.]], [[0., 2.]])
        self.assertEqual(r['before_pair_gap'], 0.)
        self.assertEqual(r['after_token_rank_in_before_strict'], 1)
        self.assertEqual(r['before_margin_over_best_other'], 0.)

    def test_reject_non_greedy_or_malformed_data(self):
        for ids, rows in [([1], [[3., 1.]]), ([True], [[0., 1.]]),
                          ([2], [[0., 1.]]), ([], []), ([0], [[np.nan, 1.]]),
                          ([0], [[np.inf, 1.]]), ([0], [[1.]]),
                          ([0], [[1., 0.], [1., 0.]])]:
            with self.subTest(ids=ids, rows=rows), self.assertRaises(ValueError):
                first_choice(ids, [1], rows, [[0., 1.]])

    def test_reject_vocab_mismatch_and_budget(self):
        with self.assertRaises(ValueError): first_choice([0], [1], [[2., 0.]], [[0., 2., 1.]])
        with self.assertRaises(ValueError): first_choice([0]*65, [1], [[1., 0.]]*65, [[0., 1.]])

    def test_selection_keeps_all_stress_losses_deduplicates_and_skips_unknown_control(self):
        records = []; independent = []; losses = []
        def evaluation(flag):
            return {'status': 'pass' if flag else 'logic_failure', 'examples': [{'passed': flag}]}
        for backend in ('CPU', 'Metal'):
            for task, ids in [('lost', [1]), ('same', [0]), ('unknown', [1]), ('gain', [1])]:
                records.append({'group': 'g', 'task': task, 'backend': backend, 'token_ids': ids,
                                'baselines': {'v97': {'token_ids': [0]}}})
                old, new = evaluation(task != 'gain'), evaluation(task != 'lost')
                if task == 'unknown': old = {'status': 'uncovered_by_independent_subset', 'examples': []}
                independent.append({'group': 'g', 'task': task, 'backend': backend,
                                    'v97': {'primary': old, 'stress': None},
                                    'candidate': {'primary': new, 'stress': None}})
            for index in (0, 1):
                losses.append({'group': 'g', 'task': 'lost', 'backend': backend,
                               'baseline': 'v97', 'subset': 'stress', 'example_index': index})
        cases = selected({'known': records}, {'EVERY_regression': losses, 'rows': {'known': independent}})
        self.assertEqual(len(cases), 6)
        self.assertEqual(sum(len(c['lost_examples']) for c in cases), 4)
        self.assertEqual([c['record']['task'] for c in cases if c['kind'] == 'gain_control'], ['gain', 'gain'])


if __name__ == '__main__': unittest.main()
