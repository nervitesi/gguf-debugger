import unittest,numpy as np
from experiments.multiprompt_readout_rounding import joint_metrics

class CombinedRoundingWinnerTests(unittest.TestCase):
    def metrics(self,effects,unselected_id=0,old_winner=7):
        s=np.array([[10.,9.999],[0.,0.]])
        return joint_metrics([-1,7],[7,8],s,np.array([-10.,-10.]),s,np.array([-10.,-10.]),np.array([unselected_id,0]),np.array([old_winner,0]),np.array(effects),np.zeros((2,1),dtype='<f2'),np.zeros((2,1)))
    def test_two_individually_safe_rows_can_jointly_swap_protected_winner(self):
        self.assertGreater(10.-.0006,9.999);self.assertLess(9.999+.0005,10.)
        r=self.metrics([[-.0006,.0005],[2.,0.]])
        self.assertTrue(r['checks']['all_cross_row_drift_within_guard'])
        self.assertFalse(r['checks']['all277_protected_predicted_winners']);self.assertFalse(r['joint_source_gates_pass'])
    def test_complete_target_and_unchanged_protection_pass_jointly(self):
        r=self.metrics([[0.,0.],[2.,0.]])
        self.assertTrue(r['joint_source_gates_pass']);self.assertEqual(r['minimum_joint_nominal_margin'],2.)
