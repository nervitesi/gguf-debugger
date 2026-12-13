import unittest
import numpy as np
from experiments.teacher_protected_native import role_metrics


class NativeProtectionMetricsTests(unittest.TestCase):
    def test_observed_native_F32_drift_can_fail_even_when_nominal_shift_is_point001(self):
        old=np.array([0.,12.,0.],dtype='<f4');new=old.copy();new[1]=np.float32(12.+.001)
        r=role_metrics(old,new,[1]);self.assertGreater(r['maximum_native_drift'],.001);self.assertFalse(r['passed']);self.assertTrue(r['native_argmax_preserved'])

    def test_cap_pass_is_not_enough_when_native_winner_changes(self):
        old=np.array([1.,.9995,0.],dtype='<f4');new=old.copy();new[1]=np.float32(1.0001)
        r=role_metrics(old,new,[1]);self.assertTrue(r['drift_gate_pass']);self.assertFalse(r['passed'])

    def test_every_edited_row_is_checked_not_only_the_winner(self):
        old=np.array([20.,2.,3.],dtype='<f4');new=old.copy();new[2]=np.float32(3.002)
        r=role_metrics(old,new,[1,2]);self.assertEqual(r['worst_token_id'],2);self.assertFalse(r['passed'])

    def test_requires_actual_complete_f32_rows_and_distinct_integer_ids(self):
        old=np.array([1.,0.,0.],dtype='<f4');self.assertTrue(role_metrics(old,old.copy(),[0,1])['passed'])
        for a,b,ids in [(old.astype(float),old.astype(float),[0]),(old,old[:2],[0]),(old,old,[True]),(old,old,[1,1]),(old,old,[3])]:
            with self.assertRaises(ValueError):role_metrics(a,b,ids)
