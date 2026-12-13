import unittest
import numpy as np
from experiments.f16_neighbor_row import scan_neighbors


class F16NeighborTests(unittest.TestCase):
    def run_scan(self,H,old,stored,protected,margin,**kw):
        n=len(H)
        return scan_neighbors(H,old,stored,np.array(protected,dtype=bool),margin,np.full(n,-10.),np.zeros(n),np.zeros(n,dtype=int),7,**kw)

    def test_one_representable_step_can_fix_protected_rounding(self):
        row,winner,records=self.run_scan([[1.,0.],[0.,1.]],[1.,0.],[1.0009765625,2.],[True,False],[-1.,0.],max_drift=.0001)
        self.assertEqual(len(records),4);self.assertEqual(row.dtype,np.dtype('<f2'));self.assertEqual(row.tolist(),[1.,2.])
        self.assertTrue(winner['gates_pass']);self.assertEqual(winner['cell'],0)

    def test_no_proposal_may_destroy_another_protected_state(self):
        row,winner,records=self.run_scan([[1.,0.],[0.,1.],[0.,1.]],[1.,2.],[1.0009765625,2.],[True,True,False],[0.,0.,0.])
        self.assertIsNone(winner);self.assertIsNone(row);self.assertEqual(len(records),4)

    def test_global_winner_does_not_mean_first_eligible_neighbour(self):
        row,winner,records=self.run_scan([[0.,1.],[1.,0.]],[0.,1.],[2.,1.0009765625],[True,False],[0.,0.],max_drift=.0001)
        self.assertGreater(winner['scan_index'],0);self.assertEqual(winner['cell'],1);self.assertEqual(row.tolist(),[2.,1.])

    def test_failure_stays_failure_without_second_step(self):
        row,winner,records=self.run_scan([[1.,0.],[0.,1.]],[1.,0.],[1.00390625,2.],[True,False],[0.,0.],max_drift=.0001)
        self.assertEqual(len(records),4);self.assertFalse(winner['gates_pass']);self.assertGreater(winner['max_protected_drift'],.0001)

    def test_nonfinite_or_wrong_shapes_rejected(self):
        with self.assertRaises(ValueError):self.run_scan([[1.,0.],[0.,1.]],[1.],[1.,2.],[True,False],[0.,0.])
        with self.assertRaises(ValueError):self.run_scan([[float('nan'),0.],[0.,1.]],[1.,0.],[1.,2.],[True,False],[0.,0.])

    def test_independent_half_bits_match_adjacency_at_signed_zero_and_extremes(self):
        from experiments.audit_f16_neighbor_row import half_neighbor_bits
        for value in (0.,-0.,1.,-1.,65504.,-65504.,2.**-24,-2.**-24):
            for direction,target in enumerate((-np.inf,np.inf)):
                with np.errstate(over='ignore'):expected=np.nextafter(np.float16(value),np.float16(target),dtype=np.float16)
                actual=half_neighbor_bits(value,direction)
                self.assertEqual(np.asarray([actual],dtype='<f2').tobytes(),np.asarray([expected],dtype='<f2').tobytes())
