"""E1 closure must represent timed-out rows and excluded models honestly."""
from copy import deepcopy
import unittest

from research.e1 import closure as c, verify as v


class TestClosure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.variants, docs, _, _ = v.inputs()
        cls.arms = docs['solutions']['arms']

    def report(self, name):
        return v.read(v.HERE / 'rounding' / (name + '.json'))

    def inspect(self, report):
        name = report['arm']
        return c.inspect(name, self.arms[name], self.variants, report)

    def test_time_limit_with_a_feasible_point_is_not_a_failure(self):
        r = self.report('edit_TC_on_A')
        x = self.inspect(r)
        self.assertEqual(x['solver_status_counts']['1'], 16)
        self.assertEqual(x['no_valid_solution_at_time_limit'], 9)
        self.assertEqual(x['feasible'], 16)
        r['eligible'] = True
        with self.assertRaisesRegex(ValueError, 'Incomplete matrix'):
            self.inspect(r)

    def test_all_placebo_positions_protected(self):
        r = self.report('placebo_on_A')
        self.assertEqual(self.inspect(r)['rows'], 25)
        r['rows'][0].update(protected=764, targets=1)
        with self.assertRaisesRegex(ValueError, 'Constraint counts'):
            self.inspect(r)

    def test_joint_drift_and_missing_row(self):
        good = self.report('edit_T_on_B')
        self.assertTrue(self.inspect(good)['eligible'])
        bad = deepcopy(good)
        bad['joint']['maximum_cross_drift'] = .000991
        with self.assertRaisesRegex(ValueError, 'Joint result'):
            self.inspect(bad)
        good['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'Missing'):
            self.inspect(good)

    def test_failed_or_missing_native_contexts_cannot_reach_free_test(self):
        audit = dict(eligible=['edit_T_on_A'], rows=145, feasible=100, arms=[])
        groups = ['base', 'in_context']
        accepted = {'edit_T_on_A': True}
        with self.assertRaisesRegex(ValueError, 'Free cohorts'):
            c.inventory(audit, accepted, groups)
        with self.assertRaisesRegex(ValueError, 'ineligible'):
            c.inventory(audit, {}, groups)
        with self.assertRaisesRegex(ValueError, 'Free cohorts'):
            c.inventory(audit, {'edit_T_on_A': False}, groups + ['edit_T_on_A'])
        result = c.inventory(audit, accepted, groups + ['edit_T_on_A'])
        self.assertEqual(result['registered_free'], 120)
        self.assertEqual(result['additional_exploratory'], 80)
        self.assertEqual(result['missing_by_design'], 200)
