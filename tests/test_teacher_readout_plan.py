import unittest
import numpy as np
from experiments.teacher_readout_plan import joint_rhs,solve_joint


class TeacherJointReadoutTests(unittest.TestCase):
    def test_shared_solve_protects_source_and_cross_row_teacher_states(self):
        H=np.eye(3);labels=np.array([-1,7,9]);tokens=np.array([7,9]);old=np.zeros((3,2));unedited=np.zeros(3)
        B,margin=joint_rhs(labels,tokens,old,unedited);d,e,n,rank,s=solve_joint(H,B)
        self.assertTrue(np.array_equal(B,[[0,0],[1.1,0],[0,1.1]]));self.assertEqual(rank,3)
        np.testing.assert_allclose(H@d,B);self.assertLess(max(e),1e-12)

    def test_repeated_targets_are_all_constrained_and_zero_RHS_columns_remain_zero(self):
        labels=np.array([-1,7,7,9]);tokens=np.array([7,9]);old=np.array([[0,0],[0,0],[0,0],[0,10.]])
        B,margin=joint_rhs(labels,tokens,old,np.zeros(4));d,e,n,rank,s=solve_joint(np.eye(4),B)
        self.assertEqual(np.count_nonzero(B[:,0]),2);self.assertTrue(np.all(B[:,1]==0));self.assertTrue(np.all(d[:,1]==0))

    def test_indistinguishable_states_with_different_targets_fail_joint_residual(self):
        H=np.array([[1.,0.],[0.,1.],[0.,1.]]);labels=np.array([-1,7,9]);tokens=np.array([7,9])
        B,_=joint_rhs(labels,tokens,np.zeros((3,2)),np.zeros(3));d,e,n,rank,s=solve_joint(H,B)
        self.assertGreater(min(e),.5)

    def test_competing_selected_row_is_included_in_desired_margin(self):
        B,margin=joint_rhs(np.array([-1,7]),np.array([7]),np.array([[0.],[2.]]),np.array([0.,5.]))
        self.assertAlmostEqual(B[1,0],4.1)
        B,_=joint_rhs(np.array([-1,7,9]),np.array([7,9]),np.array([[0.,0.],[2.,7.],[0.,0.]]),np.zeros(3))
        self.assertAlmostEqual(B[1,0],6.1)

    def test_malformed_or_missing_role_and_token_rows_are_rejected(self):
        for labels,tokens in [(np.array([True,False]),np.array([7])),(np.array([-1,7]),np.array([7,7])),(np.array([-1,8]),np.array([7])),(np.array([7,7]),np.array([7]))]:
            with self.assertRaises(ValueError):joint_rhs(labels,tokens,np.zeros((len(labels),len(tokens))),np.zeros(len(labels)))
