"""Reject an apparently successful local edit if its controls are contaminated."""
import unittest
import numpy as np
from experiments.swiglu_causal_diagnostic import check_edit,check_prefix


class CausalDiagnosticGuards(unittest.TestCase):
    def test_exact_selected_edit_and_sham(self):
        a=np.arange(5120,dtype='<f4');b=a.copy();b[4866]=0
        self.assertEqual(check_edit(a,b,0),(4866.,0.))
        self.assertEqual(check_edit(a,a.copy(),1),(4866.,4866.))
        b[4865]=0
        with self.assertRaises(ValueError):check_edit(a,b,0)
        with self.assertRaises(ValueError):check_edit(a,a,0)

    def test_nonfinite_or_incomplete_snapshots_rejected(self):
        a=np.arange(5120,dtype='<f4');b=a.copy();b[0]=np.nan
        for x,y in ((a,b),(a,b[:1]),(a.reshape(2,-1),a.reshape(2,-1))):
            with self.assertRaises(ValueError):check_edit(x,y,1)

    def test_previous_row_and_sham_change_rejected(self):
        a=np.zeros((4,151936),dtype='<f4');b=a.copy();b[3,1290]=2
        self.assertEqual(check_prefix(b.tobytes(),a.tobytes(),False),2.)
        with self.assertRaises(ValueError):check_prefix(b.tobytes(),a.tobytes(),True)
        b[0,1290]=2
        with self.assertRaises(ValueError):check_prefix(b.tobytes(),a.tobytes(),False)

    def test_full_vocabulary_required_and_last_row_finite(self):
        a=np.zeros((4,151936),dtype='<f4');b=a.copy();b[-1,-1]=np.nan
        with self.assertRaises(ValueError):check_prefix(b.tobytes(),a.tobytes(),False)
        with self.assertRaises(ValueError):check_prefix(a[:-1].tobytes(),a[:-1].tobytes(),False)
