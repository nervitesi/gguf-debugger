import unittest
import numpy as np
from experiments.content_row_candidate import select_stored


class ContentRowStorageTests(unittest.TestCase):
    def test_nearest_baseline_included_and_preferred_at_tied_protected_drift(self):
        H=np.eye(2);old=np.array([0.,0.]);nearest=np.array([0.,2.],dtype='<f2');protected=np.array([True,False])
        row,winner,records=select_stored(H,old,nearest,protected,np.zeros(2),np.zeros(2),np.ones(2),np.zeros(2,dtype=int),3)
        self.assertEqual(len(records),5);self.assertEqual(winner['scan_index'],-1)
        self.assertEqual(row.tobytes(),nearest.tobytes());self.assertTrue(winner['gates_pass'])

    def test_candidate_that_crosses_protected_native_winner_is_rejected(self):
        H=np.array([[0.,1.],[0.,1.]]);old=np.zeros(2);nearest=np.array([0.,2.],dtype='<f2');protected=np.array([True,False])
        row,winner,records=select_stored(H,old,nearest,protected,np.zeros(2),np.zeros(2),np.ones(2),np.zeros(2,dtype=int),3)
        self.assertIsNone(row);self.assertIsNone(winner)
        self.assertTrue(all(not r['eligible'] for r in records))
