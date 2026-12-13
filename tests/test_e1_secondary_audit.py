"""Independent E1 path and F16 audit checks without protected data."""
from copy import deepcopy
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    scipy = None

if scipy is not None:
    from research.e1 import audit_rounding as audit, common, paths


@unittest.skipUnless(scipy, 'Requires NumPy and SciPy')
class TestSecondaryAudit(unittest.TestCase):
    def setUp(self):
        self.table = dict(H=np.eye(2), row_ids=np.array([5, 6]), labels=np.array([5, -1]),
                          active=np.array([True, False]), old=np.zeros((2, 2)),
                          delta=np.array([[1.25, 0.], [0., 0.]]),
                          selected=np.zeros((2, 2)), native=np.zeros((2, 2)),
                          native_other=np.array([0., 2.]), other=np.array([0., 2.]),
                          other_id=np.array([7, 7]), winner=np.array([5, 7]))
        self.stored = self.table['delta'].T.astype('<f2')
        self.rows = [dict(row_id=5, feasible=True, status=0, flips=0,
                          winners_preserved=True, norm_box_upper_bound=1.25,
                          drift=0., stored_norm=1.25, minimum_margin=1.25,
                          protected=1, targets=1, stored_sha256=common.array_sha(self.stored[0]),
                          bit_sha256=common.array_sha(np.array([False, False])))]

    def test_cells_and_joint_competitor(self):
        audit.inspect_stored(self.table, self.stored, self.rows)
        self.table['native_other'][0] = .5
        with self.assertRaisesRegex(ValueError, 'Teacher margin'):
            audit.inspect_stored(self.table, self.stored, self.rows)
        self.stored[0, 0] = 2.
        self.rows[0]['stored_sha256'] = common.array_sha(self.stored[0])
        with self.assertRaisesRegex(ValueError, 'adjacent'):
            audit.inspect_stored(self.table, self.stored, self.rows)

    def test_wrong_role_or_partial_export_rejected(self):
        report = dict(arm='toy', plan_sha256=audit.PLAN_SHA, rows=deepcopy(self.rows),
                      eligible=True, joint={'passed': True})
        self.assertEqual(audit.check_receipts(report, 'toy', self.table), [])
        report['rows'][0]['feasible'] = False
        with self.assertRaisesRegex(ValueError, 'Partial'):
            audit.check_receipts(report, 'toy', self.table)
        report.update(eligible=False, joint=None)
        self.assertEqual(audit.check_receipts(report, 'toy', self.table), [5])
        report['rows'][0]['row_id'] = 8
        with self.assertRaisesRegex(ValueError, 'reordered'):
            audit.check_receipts(report, 'toy', self.table)

    def test_first_error_is_not_conditional_fork_accuracy(self):
        data = np.array([[0., 2., 3.], [4., 1., 0.]])
        old = data.copy()
        path = paths.describe(data, [1, 0], 1, 2)
        self.assertTrue(np.array_equal(old, data))
        self.assertEqual(path['first_error'], 0)
        self.assertEqual(path['fork_own_minus_partner'], 4.)
        trial = {'variants': {v: {'fork': 1, 'arms': {'test': path}} for v in ('a', 'b')}}
        pair = dict(id='a', pair_id='b', family='T', role='target')
        counts = paths.pairs_by_arm(trial, [pair])['T/test']
        self.assertEqual(counts['both_fork_winners'], 1)
        self.assertEqual(counts['both_reach_fork'], 0)
        self.assertEqual(counts['both_complete'], 0)
