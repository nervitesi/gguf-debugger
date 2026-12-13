"""Small synthetic E1 checks. No E1 solver runs on production inputs."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    scipy = None

if scipy is not None:
    from gguf_debugger import constrained_f16_rounding_guarded as v151
    from research.e1 import rounding as r


def small(n=2, all_protected=False):
    mask = np.ones(n, dtype=bool)
    mask[-1] = all_protected
    h = np.column_stack((mask, ~mask)).astype(float)
    return dict(activations=h, original_row=np.array([1., 0.]),
                ideal_row=np.array([.9995, 1.1]), protected=mask,
                base_margin=mask.astype(float), native_target=mask.astype(float),
                native_best_other=np.zeros(n), native_winner=np.full(n, 5), row_id=5)


@unittest.skipUnless(scipy, 'Optional SciPy backend required')
class Rounding(unittest.TestCase):
    def test_same_choice_and_drift_as_original_v151_on_shared_domain(self):
        for scale in (1., 2., 3.):
            a = small()
            for field in ('activations', 'base_margin', 'native_target'):
                a[field][0] *= scale
            orig = v151.plan_rounding(**{k: v.tolist() if isinstance(v, np.ndarray) else v
                                          for k, v in a.items()})
            row, stored = r.row_plan(**a, placebo=False)
            self.assertEqual(row['feasible'], orig['source_checks_pass'])
            if row['feasible']:
                self.assertEqual(stored.tolist(), orig['stored_values'])
                self.assertEqual(row['drift'], orig['protected_drift_max_abs'])
                self.assertEqual(row['minimum_margin'], orig['minimum_edit_nominal_margin'])

    def test_largest_actual_geometry_with_no_dropped_constraints(self):
        a = small(765)
        a['activations'] = np.pad(a['activations'], ((0, 0), (0, 894)))
        for key in ('original_row', 'ideal_row'):
            a[key] = np.pad(a[key], (0, 894))
        row, values = r.row_plan(**a, placebo=False)
        self.assertTrue(row['feasible'])
        self.assertEqual((row['targets'], row['protected'], len(values)), (1, 764, 896))
        with self.assertRaisesRegex(ValueError, 'Geometry'):
            r.row_plan(**small(766), placebo=False)

    def test_placebo_has_no_positive_labels(self):
        a = small(755, True)
        row, _ = r.row_plan(**a, placebo=True)
        self.assertTrue(row['feasible'])
        self.assertIsNone(row['minimum_margin'])
        self.assertEqual((row['targets'], row['protected']), (0, 755))
        with self.assertRaisesRegex(ValueError, 'Wrong roles'):
            r.row_plan(**a, placebo=False)
        with self.assertRaisesRegex(ValueError, 'Wrong roles'):
            r.row_plan(**small(), placebo=True)

    def test_timeout_without_integer_solution_cannot_export(self):
        for solution in (None, np.array([0., .5]), np.array([0., np.nan])):
            reply = SimpleNamespace(x=solution, status=1, message='timed out')
            with patch.object(r, 'milp', return_value=reply) as solve:
                row, stored = r.row_plan(**small(), placebo=False)
                solve.assert_called_once()
                self.assertFalse(row['feasible'])
                self.assertIsNone(stored)

    def test_guard_detects_drift_despite_solver_status(self):
        a = small()
        a['ideal_row'][0] = 0.99
        reply = SimpleNamespace(x=np.array([0., 0.]), status=0, message='optimal')
        with patch.object(r, 'milp', return_value=reply):
            row, stored = r.row_plan(**a, placebo=False)
            self.assertFalse(row['feasible'])
            self.assertIsNone(stored)

    def test_joint_competitor_and_inactive_changes(self):
        t = dict(row_ids=np.array([1, 2]), active=np.array([True, False]),
                 labels=np.array([1, -1]), H=np.eye(2), old=np.zeros((2, 2)),
                 delta=np.array([[1.25, 0.], [0., 0.]]), selected=np.zeros((2, 2)),
                 native=np.zeros((2, 2)), native_other=np.array([0., 1.]),
                 other_id=np.array([6, 6]), winner=np.array([1, 6]), other=np.array([0., 1.]))
        stored = t['delta'].T.astype('<f2')
        self.assertTrue(r.joint(t, stored)['passed'])
        t['native_other'][0] = .5
        self.assertFalse(r.joint(t, stored)['passed'])
        stored[1, 0] = 1.
        with self.assertRaisesRegex(ValueError, 'Inactive'):
            r.joint(t, stored)
        stored[1, 0] = 0.
        stored[0, 0] = 2.
        with self.assertRaisesRegex(ValueError, 'cell'):
            r.joint(t, stored)

    def test_fitting_and_held_out_names_are_disjoint(self):
        from research.e1 import common as c
        for name, (states, _) in c.COUNTS.items():
            train = c.source_variants(name)
            test = [v for v in c.variants() if v['half'] != name[-1]]
            self.assertEqual(len(test), 40)
            self.assertTrue(set(v['name_set'] for v in train).isdisjoint(v['name_set'] for v in test))
            self.assertFalse(any(v['rule'] == 'ceil' for v in train))
            self.assertEqual(277 + sum(len(v['desired_token_ids_including_EOS']) for v in train), states)
