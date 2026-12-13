"""Public tests for real model checks, pairing and independent held-out assessment."""
from copy import deepcopy
import unittest

from research.e1 import candidates as c, verify as v


class TestCandidates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.items, cls.docs, cls.plan, cls.data = v.inputs()
        cls.name = 'edit_T_on_A'
        cls.prefix = v.HERE / 'native' / (cls.name + '.json')
        cls.auth = v.read(cls.prefix)
        cls.fit = cls.docs['solutions']['arms'][cls.name]

    def test_native_omission_or_precision_violation(self):
        for key in ('native_completed', 'unedited_bit_exact', 'maximum_native_drift'):
            bad = deepcopy(self.auth)
            bad[key] = 0
            with self.assertRaises(ValueError, msg=key):
                c.native(self.name, self.fit, bad, self.plan['model_sha256'])
        bad = deepcopy(self.auth)
        bad['contexts'][0]['backend'] = 'CPU' if bad['contexts'][0]['backend'] == 'Metal' else 'Metal'
        with self.assertRaisesRegex(ValueError, 'Backend'):
            c.native(self.name, self.fit, bad, self.plan['model_sha256'])

    def test_split_must_involve_changed_token(self):
        a = dict(token_ids=[1, 2, 9])
        b = dict(token_ids=[1, 4, 3], comparison=dict(reference='base_free', shared_rows=2,
                 unedited_words_different=0, split=dict(step_1based=2, reference_id=2,
                 actual_id=4, previous_argmax=2, score_previous_minus_new=[1., -2.])))
        c.compare_free(a, b, [4])
        with self.assertRaisesRegex(ValueError, 'changed score'):
            c.compare_free(a, b, [9])
        b['comparison']['shared_rows'] = 3
        with self.assertRaisesRegex(ValueError, 'Split'):
            c.compare_free(a, b, [2])

    def test_no_training_half_in_pooled_data(self):
        bad = deepcopy(self.docs)
        bad['solutions']['arms'][self.name]['training_ids'][0] = self.plan['groups'][self.name][0]
        with self.assertRaisesRegex(ValueError, 'Training data'):
            c.fold(self.name, self.items, bad, self.plan, self.data)

    def test_free_split_after_forced_prefix_is_not_validated(self):
        pred = dict(stored_winners=[1, 2, 3], stored_desired_margin=[1., -2., 3.],
                    first_free_error=1, shared_inputs=2, actual_margin_at_error=-2.,
                    f64_vs_stored_disagreements=[], f64_vs_native_disagreements=[],
                    stored_vs_native_disagreements=[])
        args = pred, [1, 2, 3], dict(token_ids=[1, 2, 4]), [1, 5, 3], {1, 2, 3, 4, 5}
        stats = c.compare_reference(*args)
        self.assertEqual(stats['common_to_real_generation'], 2)
        pred['shared_inputs'] = 3
        with self.assertRaisesRegex(ValueError, 'Real inputs'):
            c.compare_reference(*args)

    def test_pooled_two_folds(self):
        summary = c.compute('edit_T')
        v.equal(summary, v.read(v.HERE / 'candidates/edit_T.json'), 'Pooled result')
        self.assertEqual(summary['changes']['example_gains'], 101)
        self.assertEqual(summary['changes']['example_losses'], 160)
        self.assertEqual(summary['edited']['complete_pairs'], 0)
