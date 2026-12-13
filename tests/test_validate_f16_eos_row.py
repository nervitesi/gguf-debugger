import unittest
import numpy as np
from experiments.validate_f16_eos_row import nonEOS_equal


class NativeEOSIsolationTests(unittest.TestCase):
    def test_only_selected_logit_can_change_in_every_frame(self):
        before=np.arange(12,dtype='<f4').reshape(3,4);after=before.copy();after[:,2]+=17
        self.assertEqual(nonEOS_equal(before.tobytes(),after.tobytes(),4,2),3)
        after[2,1]+=1
        with self.assertRaises(ValueError):nonEOS_equal(before.tobytes(),after.tobytes(),4,2)

    def test_signed_zero_bit_change_outside_EOS_rejected(self):
        before=np.zeros(4,dtype='<f4');after=before.copy();after[0]=-0.
        with self.assertRaises(ValueError):nonEOS_equal(before.tobytes(),after.tobytes(),4,2)

    def test_truncated_empty_or_different_row_count_rejected(self):
        for a,b in [(b'',b''),(bytes(16),bytes(15)),(bytes(16),bytes(32))]:
            with self.assertRaises(ValueError):nonEOS_equal(a,b,4,2)
