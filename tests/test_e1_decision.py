"""Regression cases for E1's held-out decision, without model or trace data."""
import unittest

from experiments import e1_analysis as A
from experiments import e1_minimal_pairs as P


def study(gained=16, preserved=0, lost=0, eligible=32, placebo=False):
    """Two paraphrases per name set. Control availability is independent of targets."""
    pairs = []
    for i in range(32):
        fixed = i < gained
        kept = gained <= i < gained + preserved
        broken = gained + preserved <= i < gained + preserved + lost
        before, after = kept or broken, kept or fixed
        pairs.append(dict(
            family='D' if i < 16 else 'T', name_set=(i % 16) // 2,
            target=f't{i}', control=f'c{i}', base=before, base_control=i < eligible,
            edit_TC=after, edit_TC_fixed_target=fixed, edit_TC_broke_control=broken,
            edit_T=after, edit_T_fixed_target=fixed, edit_T_broke_control=broken,
            in_context=before, placebo_any_seed=placebo, placebo_per_seed=[placebo] * 5))
    return {'pairs': pairs, 'fits': {f'edit_TC_on_{h}': {'accepted': True} for h in 'AB'},
            'ceil_controls': {a: {'eligible': 16, 'broken': 0, 'unobserved': 0}
                              for a in ('edit_TC', 'edit_T')}}


class DecisionRegression(unittest.TestCase):
    def test_registered_schedule_permits_evidence_independent_of_order(self):
        variants, _ = P.build_variants()
        targets = [v for v in variants if v['role'] == 'target']
        data = study()
        for pair, target in zip(data['pairs'], targets, strict=True):
            pair.update(family=target['family'], name_set=target['name_set'],
                        target=target['id'], control=target['pair_id'])
        data['pairs'].reverse()
        self.assertEqual(A.decide(data)['verdict'], 'rule_evidence')
        # All 32 entries remain, but the wrong group has three paraphrases.
        pair, other = data['pairs'][0], data['pairs'][-1]
        pair.update(family=other['family'], name_set=other['name_set'])
        self.assertEqual(A.decide(data)['verdict'], 'inconclusive')

    def test_removing_an_entire_paraphrase_group_is_inconclusive(self):
        data = study()
        del data['pairs'][-2:]
        self.assertEqual(A.decide(data)['verdict'], 'inconclusive')

    def test_exact_families_names_and_disjoint_roles_are_required(self):
        for field, value in (('family', 'other'), ('name_set', 8), ('name_set', False)):
            with self.subTest(field=field, value=value):
                data = study()
                for p in data['pairs'][:2]:
                    p[field] = value
                self.assertEqual(A.decide(data)['verdict'], 'inconclusive')
        data = study()
        data['pairs'][0]['control'] = data['pairs'][-1]['target']
        self.assertEqual(A.decide(data)['verdict'], 'inconclusive')

    def test_missing_or_non_boolean_fit_is_not_a_pass(self):
        for value in (None, 1, 'no'):
            data = study()
            data['fits']['edit_TC_on_B']['accepted'] = value
            self.assertEqual(A.decide(data)['verdict'], 'inconclusive')
        data = study()
        data['fits']['edit_TC_on_A']['accepted'] = False
        self.assertEqual(A.decide(data)['verdict'], 'infeasible_contrast_fit')
        del data['fits']['edit_TC_on_A']
        self.assertEqual(A.decide(data)['verdict'], 'inconclusive')

    def test_more_than_sixteen_ceil_controls_is_inconclusive(self):
        data = study()
        data['ceil_controls']['edit_TC']['eligible'] = 17
        self.assertEqual(A.decide(data)['verdict'], 'inconclusive')

    def test_incomplete_or_impossible_pair_is_inconclusive(self):
        for changes in ({'target': ''}, {'name_set': None}, {'placebo_per_seed': 1},
                        {'base': True, 'edit_TC_fixed_target': True},
                        {'edit_TC': False, 'edit_TC_fixed_target': True}):
            with self.subTest(changes=changes):
                data = study()
                data['pairs'][0].update(changes)
                self.assertEqual(A.decide(data)['verdict'], 'inconclusive')

    def test_december_first_counterexample_not_accepted(self):
        verdict = A.decide(study(gained=5, lost=27))
        self.assertNotEqual(verdict['verdict'], 'rule_evidence')
        self.assertEqual((verdict['base_consistent'], verdict['edit_TC_consistent']), (27, 5))
        self.assertEqual(verdict['p_value_one_sided'], 1/32)
        self.assertEqual(verdict['edit_TC_controls_broken_among_fixed'], 0)
        self.assertEqual(verdict['edit_TC_controls_broken'], 27)
        self.assertEqual(verdict['break_rate'], 27/32)
        self.assertEqual(verdict['edit_T_break_rate'], 27/32)

    def test_placebo_can_lose_without_the_edit_learning_anything(self):
        verdict = A.decide(study(gained=0, preserved=16))
        self.assertLess(verdict['p_value_one_sided'], A.ALPHA)
        self.assertEqual(verdict['vs_base']['p_value_one_sided'], 1.0)
        self.assertNotEqual(verdict['verdict'], 'rule_evidence')

    def test_only_previously_correct_controls_are_at_risk(self):
        # Seven winning name sets and one losing set clear the paired sign gate.
        data = study(gained=14, lost=2, eligible=19)
        v = A.decide(data)
        self.assertEqual(v['edit_TC_controls_eligible'], 19)
        self.assertEqual(v['break_rate'], 2/19)
        self.assertNotEqual(v['verdict'], 'rule_evidence')
        data['pairs'][19]['base_control'] = True
        self.assertEqual(A.decide(data)['break_rate'], 0.1)
        self.assertEqual(A.decide(data)['verdict'], 'rule_evidence')

    def test_control_loss_counts_even_with_no_newly_consistent_pair(self):
        v = A.decide(study(gained=0, lost=1))
        self.assertEqual(v['break_rate'], 1/32)
        self.assertEqual(v['edit_T_break_rate'], 1/32)
        self.assertNotEqual(v['verdict'], 'rule_evidence')

    def test_no_controls_or_incomplete_placebo_is_inconclusive(self):
        empty = A.decide(study(eligible=0))
        self.assertIsNone(empty['break_rate'])
        self.assertEqual(empty['verdict'], 'inconclusive')
        for field in ('placebo_any_seed', 'base_control', 'edit_TC', 'edit_TC_broke_control'):
            r = study()
            r['pairs'][31][field] = None
            self.assertEqual(A.decide(r)['verdict'], 'inconclusive')
        r = study()
        r['pairs'][31]['placebo_per_seed'][1] = None
        self.assertEqual(A.decide(r)['verdict'], 'inconclusive')

    def test_ceil_controls_cannot_be_hidden_by_paired_success(self):
        r = study()
        r['ceil_controls']['edit_TC']['broken'] = 1
        self.assertNotEqual(A.decide(r)['verdict'], 'rule_evidence')
        del r['ceil_controls']
        self.assertNotEqual(A.decide(r)['verdict'], 'rule_evidence')

    def test_repeated_paraphrases_do_not_count_as_independent_wins(self):
        v = A.decide(study(gained=6))
        self.assertLess(v['p_value_one_sided'], A.ALPHA)
        self.assertEqual(v['by_name_set']['base']['b'], 3)
        self.assertEqual(v['by_name_set']['base']['p_value_one_sided'], 1/8)
        self.assertEqual(v['verdict'], 'inconclusive')

    def test_positive_control_beats_base_and_placebo_and_preserves_controls(self):
        v = A.decide(study())
        self.assertEqual(v['verdict'], 'rule_evidence')
        self.assertEqual(v['break_rate'], 0)
        self.assertEqual(v['vs_base']['b'], 16)
        self.assertEqual(v['by_name_set']['placebo_any_seed']['b'], 8)
        self.assertEqual(v['vs_in_context']['b'], 16)

    def test_incomplete_secondary_edit_does_not_report_zero_loss(self):
        d = study()
        d['pairs'][-1].update(edit_T=None, edit_T_fixed_target=None, edit_T_broke_control=None)
        v = A.decide(d)
        self.assertIsNone(v['edit_T_break_rate'])
        self.assertEqual(v['verdict'], 'rule_evidence')

    def test_legacy_report_without_control_denominators_is_not_accepted(self):
        data = study(gained=5, lost=27)
        for pair in data['pairs']:
            del pair['base_control']
        self.assertEqual(A.decide(data)['verdict'], 'inconclusive')


if __name__ == '__main__':
    unittest.main()
