import unittest
import numpy as np
from experiments.teacher_readout_rounding import active_columns,joint_metrics


class TeacherRoundingJointTests(unittest.TestCase):
    def test_zero_columns_are_skipped_only_when_exactly_unchanged(self):
        self.assertEqual(active_columns(np.array([[1.,0.],[0.,0.]]),np.array([[2.,0.]])),[0])
        with self.assertRaises(ValueError):active_columns(np.zeros((2,1)),np.ones((3,1)))

    def test_joint_margin_detects_interference_between_individually_changed_rows(self):
        labels=np.array([-1,7,9]);tokens=np.array([7,9]);nominal=np.zeros((3,2));unedited=np.zeros(3);native=np.zeros((3,2));unedited_ids=np.zeros(3,dtype=int);old_ids=np.zeros(3,dtype=int);weights=np.zeros((2,2))
        effects=np.array([[0.,0.],[2.,1.5],[0.,2.]])
        m=joint_metrics(labels,tokens,nominal,unedited,native,unedited,unedited_ids,old_ids,effects,weights,weights)
        self.assertFalse(m['all_teacher_joint_nominal_margins']);self.assertAlmostEqual(m['minimum_joint_nominal_margin'],.5)

    def test_joint_protected_winner_can_fail_even_when_each_row_stays_below_old_rival(self):
        labels=np.array([-1,7,9]);tokens=np.array([7,9]);native=np.array([[2.,1.999],[0.,0.],[0.,0.]]);unedited=np.zeros(3);ids=np.zeros(3,dtype=int);old_ids=np.array([7,0,0]);weights=np.zeros((2,2))
        effects=np.array([[-.0008,.0008],[2.,0.],[0.,2.]])
        m=joint_metrics(labels,tokens,native,unedited,native,unedited,ids,old_ids,effects,weights,weights)
        self.assertFalse(m['all263_original_predicted_winners']);self.assertTrue(m['all_source_and_cross_row_drift'])
