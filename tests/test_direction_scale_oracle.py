from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiments.direction_scale_oracle import ScaleOracle,reduced_metric
from experiments.readout_margin_oracle import HeadMarginOracle
from experiments.readout_margin_qp import solve


class DirectionScaleOracleTests(unittest.TestCase):
    def test_restricted_metric_equals_full_D_objective_with_coupled_factors(self):
        d=np.array([[1.,-.4],[.3,1.],[-.2,.5]]);c=np.array([[2.,.1,0.],[.1,1.,.2],[0.,.2,3.]]);r=np.array([[1.,.4],[.4,2.]])
        k=reduced_metric(d,c,r)
        for alpha in [np.array([.3,.8]),np.array([1.,1.]),np.array([0.,.6])]:
            scaled=d*alpha;self.assertAlmostEqual(float(alpha@k@alpha),float(np.sum(scaled*(c@scaled@r))))
        self.assertGreater(np.linalg.eigvalsh(k).min(),0.)

    def test_every_token_and_both_box_boundaries_match_brute_force(self):
        h=np.array([[1.,0.],[0.,1.],[-1.,-.5],[.5,.25]]);norm=np.array([1.,2.]);d=np.array([[1.,.2],[.3,1.]])
        response=np.array([[1.,.25],[.1,1.]]);targets=np.array([0,1]);logits=np.array([[0.,1.,-1.,.5],[.2,0.,-2.,.1]])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'head';path.write_bytes(h.astype('<f4').tobytes());head={'dimensions':[2,4],'type':'F32','nbytes':32,'file_offset':0}
            base=HeadMarginOracle(path,head,norm,response,targets,logits)
            oracle=ScaleOracle(base,d)
            for values in [[.2,.7],[-10.,.5],[.5,10.]]:
                alpha=np.array(values);got=oracle(alpha[:,None]);violation=float(got['bound']-np.array(got['left'])@alpha)
                all_values=[]
                for i,t in enumerate(targets):
                    for rival in range(4):
                        if rival!=t:all_values.append(float(logits[i,rival]-logits[i,t]+1.01-((h[t]-h[rival])*norm)@(d*alpha)@response[i]))
                all_values.extend(-alpha);all_values.extend(alpha-1)
                self.assertAlmostEqual(violation,max(all_values))
            self.assertEqual(base.competitors_checked,18);self.assertEqual(oracle.box_constraints_checked,12)

    def test_box_constrained_QP_has_known_optimum_and_does_not_amplify_a_factor(self):
        # Token-like constraints alpha0>=.25, alpha1>=.4; upper1 must
        # remain in oracle even when the coupled metric favors >1.
        class Head:
            def __call__(self,d):
                alpha=d.diagonal();bounds=np.array([.25,.4]);j=int(np.argmax(bounds-alpha));left=np.zeros(2);left[j]=1
                right=np.zeros(2);right[j]=1
                return {'key':(j,0),'left':left,'right':right,'bound':float(bounds[j])}
        oracle=ScaleOracle(Head(),np.eye(2));k=np.array([[1.,-2.],[-2.,5.]])
        alpha,cert=solve(k,np.ones((1,1)),np.ones((2,1)),oracle)
        # For alpha1=.4, unconstrained alpha0=.8 is feasible and optimal.
        np.testing.assert_allclose(alpha[:,0],[.8,.4],atol=1e-10)
        self.assertLessEqual(alpha.max(),1.);self.assertLess(cert['maximum_primal_violation'],1e-7)
        k=np.array([[1.,-3.],[-3.,10.]])
        alpha,cert=solve(k,np.ones((1,1)),np.ones((2,1)),oracle)
        np.testing.assert_allclose(alpha[:,0],[1.,.4],atol=1e-10)
        self.assertTrue(any(v['key']==('box',0,'upper') for v in cert['active_constraints']))
