from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from experiments.parent_decode_calibration import splice_verified_prefix,capture_plan,run


class ParentDecodeCalibrationTests(unittest.TestCase):
    def test_splice_preserves_all_shared_input_bytes_and_replaces_only_actual_tail(self):
        old=np.array([[1.,2.],[3.,4.],[5.,6.]]);new=np.array([[1.,2.],[3.,4.],[9.,10.]])
        result=splice_verified_prefix(old,new,2);np.testing.assert_array_equal(result,new);np.testing.assert_array_equal(old[-1],[5.,6.])
        np.testing.assert_array_equal(splice_verified_prefix(old,np.vstack((new,[11.,12.])),2),np.vstack((new,[11.,12.])))

    def test_float_equal_signed_zero_is_not_a_bitwise_identical_overlap(self):
        a=np.array([[0.,1.],[2.,3.]]);b=a.copy();b[0,0]=-0.
        with self.assertRaisesRegex(ValueError,'bytes'):splice_verified_prefix(a,b,1)

    def test_only_contexts_with_different_natural_parent_tokens_need_capture(self):
        cases=[{'source_record':{'token_ids':[7,8,99]},'baselines':{'v97':{'token_ids':[7,9,99]}}},{'source_record':{'token_ids':[7,99]},'baselines':{'v97':{'token_ids':[7,99]}}}]
        self.assertEqual(capture_plan(cases),[{'case_index':0,'shared_frames':2,'parent_frames':3,'new_parent_tail_frames':1,'replay_token_ids':[7,9]}])

    def test_invalid_nonfinite_shape_and_shared_prefix_bounds_rejected(self):
        a=np.ones((2,2))
        for b,h in [(a,0),(a,3),(a,True),(np.ones((2,3)),1),(np.full((2,2),np.nan),1)]:
            with self.assertRaises(ValueError):splice_verified_prefix(a,b,h)

    def test_capture_attempt_cannot_be_implicitly_restarted(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'attempt.json').write_text('{}')
            with patch('experiments.parent_decode_calibration.read',return_value={}),patch('experiments.parent_decode_calibration.verify'):
                with self.assertRaisesRegex(ValueError,'restart'):run(d)
