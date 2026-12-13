from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.readout_coupling import scan,physical_metrics,direction_stats


class ReadoutCouplingTests(unittest.TestCase):
    def test_streamed_F16_and_F32_covariance_matches_full_source_algebra_and_blocking_is_invariant(self):
        head=np.array([[1.,2.,0.],[-2.,1.,.5],[.25,-1.,2.],[0.,0.,1.],[3.,-.5,0.]])
        norm=np.array([2.,.5,-1.]);directions=np.array([[1.,0.],[0.,1.],[.5,-.25]])
        with tempfile.TemporaryDirectory() as tmp:
            for kind,dtype in [('F16','<f2'),('F32','<f4')]:
                path=Path(tmp)/kind;path.write_bytes(b'prefix!!'+head.astype(dtype).tobytes());tensor={'dimensions':[3,5],'type':kind,'nbytes':head.size*np.dtype(dtype).itemsize,'file_offset':8}
                with mock.patch('numpy.linalg.solve',side_effect=AssertionError('no direction solve')):
                    cov,effective,p,report,_=scan(path,tensor,norm,directions,block_size=2)
                np.testing.assert_allclose(cov,head.T@head/5);np.testing.assert_allclose(effective,(head*norm).T@(head*norm)/5)
                np.testing.assert_allclose(p,(head*norm)@directions)
                self.assertFalse(report['new_directions_derived']);self.assertFalse(report['inverse_or_weight_solver_used'])
                other=scan(path,tensor,norm,directions,block_size=3);np.testing.assert_allclose(cov,other[0])

    def test_smaller_parameter_norm_can_have_larger_whole_readout_effect(self):
        cov=np.diag([100.,1.]);x=np.eye(2);y=np.zeros((2,2));h=np.zeros((2,2))
        larger=np.array([[0.,0.],[2.,0.]]);smaller=np.array([[1.,0.],[0.,0.]])
        a=physical_metrics(cov,cov,larger,x,y,x@larger.T,h,x@larger.T)
        b=physical_metrics(cov,cov,smaller,x,y,x@smaller.T,h,x@smaller.T)
        self.assertLess(b['existing_parameter_delta_L2'],a['existing_parameter_delta_L2'])
        self.assertGreater(b['coordinate_isotropic_mean_vocab_squared_gain'],a['coordinate_isotropic_mean_vocab_squared_gain'])
        self.assertEqual(b['calibration_pre_RMS_mean_vocab_squared_gain_per_state'],[100.,0.])

    def test_signed_projection_ranking_and_own_pair_exclusion_are_explicit(self):
        p=np.array([[2.],[-1.],[3.],[-4.]])
        r=direction_stats(p,[{'target':0,'source_token_id':1,'boost':5.}],top_k=2)[0]
        self.assertEqual(r['own_target_minus_source_gain'],3.)
        self.assertEqual([v['token_id'] for v in r['top_positive']],[2,0]);self.assertEqual([v['token_id'] for v in r['top_negative']],[3,1])
        self.assertAlmostEqual(r['unit_response_RMS_excluding_own_target_source'],np.sqrt(12.5))

    def test_truncation_nonfinite_and_wrong_native_state_refuse_instead_of_producing_a_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'head';path.write_bytes(np.array([1.,2.],dtype='<f4').tobytes())
            t={'dimensions':[2,2],'type':'F32','file_offset':0,'nbytes':16}
            with self.assertRaisesRegex(ValueError,'Truncated'):scan(path,t,[1.,1.],[[1.],[0.]])
            path.write_bytes(np.array([1.,2.,float('nan'),0.],dtype='<f4').tobytes())
            with self.assertRaisesRegex(ValueError,'Nonfinite'):scan(path,t,[1.,1.],[[1.],[0.]])
        with self.assertRaisesRegex(ValueError,'reconstruction'):
            physical_metrics(np.eye(2),np.eye(2),np.zeros((2,2)),np.eye(2),np.zeros((2,2)),np.ones((2,2)),np.zeros((2,2)),np.zeros((2,2)))

    def test_centered_metric_ignores_common_logit_offsets_and_equals_average_pairwise_gap_energy(self):
        head=np.array([[1.,2.,0.],[-2.,1.,.5],[.25,-1.,2.],[0.,0.,1.],[3.,-.5,0.]])
        norm=np.array([2.,.5,-1.]);directions=np.array([[1.,0.],[0.,1.],[.5,-.25]])
        results=[]
        with tempfile.TemporaryDirectory() as tmp:
            for i,values in enumerate((head,head+np.array([1e4,-1e4,5e3]))):
                path=Path(tmp)/str(i);path.write_bytes(values.astype('<f4').tobytes())
                results.append(scan(path,{'dimensions':[3,5],'type':'F32','file_offset':0,'nbytes':60},norm,directions,block_size=2))
        np.testing.assert_allclose(results[0][4]['centered_effective'],results[1][4]['centered_effective'],atol=1e-10)
        self.assertGreater(np.linalg.norm(results[1][1]),1000*np.linalg.norm(results[0][1]))
        p=results[0][2]
        for j in range(2):
            pairwise=np.mean((p[:,j,None]-p[None,:,j])**2)/2
            self.assertAlmostEqual(pairwise,results[0][3]['centered_readout_direction_Gram'][j][j])
