from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiments.readout_margin_oracle import HeadMarginOracle


class HeadMarginOracleTests(unittest.TestCase):
    def test_all_rivals_match_brute_force_including_cross_factor_responses_and_block_ties(self):
        h=np.array([[1.,2.],[-1.,1.],[0.,-.5],[3.,-1.],[1.,2.]])
        norm=np.array([2.,-.5]);responses=np.array([[1.,.25],[.1,2.]])
        logits=np.array([[2.,3.,0.,-1.,2.],[0.,-2.,3.,1.,0.]])
        targets=np.array([0,2]);d=np.array([[.3,-.5],[1.,.2]])
        expected=[]
        for i,t in enumerate(targets):
            for rival in range(len(h)):
                if rival!=t:
                    a=(h[t]-h[rival])*norm;b=responses[i];bound=logits[i,rival]-logits[i,t]+1.01
                    expected.append((float(bound-a@d@b),(i,rival),a,b,bound))
        want=sorted(expected,key=lambda v:(-v[0],v[1]))[0]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'head';p.write_bytes(b'abcd'+h.astype('<f2').tobytes())
            tensor={'type':'F16','dimensions':[2,5],'nbytes':20,'file_offset':4}
            for block in (1,2,5):
                oracle=HeadMarginOracle(p,tensor,norm,responses,targets,logits,block_size=block);got=oracle(d)
                self.assertEqual(got['key'],want[1]);np.testing.assert_allclose(got['left'],want[2]);np.testing.assert_allclose(got['right'],want[3]);self.assertAlmostEqual(got['bound'],want[4])
                self.assertEqual(oracle.competitors_checked,8)

    def test_duplicate_states_retained_and_target_never_competes_with_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'head';p.write_bytes(np.array([0.,1.,1.],dtype='<f4').tobytes())
            oracle=HeadMarginOracle(p,{'type':'F32','dimensions':[1,3],'nbytes':12,'file_offset':0},[1.],[[1.],[1.]],[0,0],[[0.,0.,0.],[0.,0.,0.]],block_size=1)
            item=oracle(np.zeros((1,1)));self.assertEqual(item['key'],(0,1));self.assertEqual(oracle.competitors_checked,4)

    def test_mutated_or_nonfinite_head_is_rejected_before_returning_constraint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'head';p.write_bytes(np.array([0.,1.],dtype='<f4').tobytes())
            tensor={'type':'F32','dimensions':[1,2],'nbytes':8,'file_offset':0}
            oracle=HeadMarginOracle(p,tensor,[1.],[[1.]],[0],[[0.,1.]])
            p.write_bytes(np.array([0.,2.],dtype='<f4').tobytes())
            with self.assertRaisesRegex(ValueError,'changed'):oracle(np.zeros((1,1)))
            p.write_bytes(np.array([0.,float('nan')],dtype='<f4').tobytes())
            oracle=HeadMarginOracle(p,tensor,[1.],[[1.]],[0],[[0.,1.]])
            with self.assertRaisesRegex(ValueError,'Nonfinite'):oracle(np.zeros((1,1)))
