import unittest
import numpy as np
from experiments.eos_matrix_algebra import basis


class EOSMatrixAlgebraTests(unittest.TestCase):
    def test_metric_protection_and_minimum_projection_for_any_left_metric(self):
        rng=np.random.default_rng(113);p=rng.normal(size=(3,12));e=rng.normal(size=(4,12));c=rng.normal(size=(3,12))
        t,report=basis(p,e,c);unit=c/np.linalg.norm(c,axis=1)[:,None];g=np.eye(12)+1000*unit.T@unit/len(c)
        np.testing.assert_allclose(p@t,0,atol=1e-12);np.testing.assert_allclose(t.T@g@t,np.eye(4),atol=1e-12)
        # Construct an arbitrary protected-feasible matrix, then project it.
        _,_,v=np.linalg.svd(p,full_matrices=True);delta=rng.normal(size=(5,9))@v[3:]
        projected=(delta@g@t)@t.T
        np.testing.assert_allclose(delta@e.T,projected@e.T,atol=1e-11)
        h=rng.normal(size=(5,5));left=h@h.T+np.eye(5)
        objective=lambda d:float(np.trace(left@d@g@d.T))
        self.assertLessEqual(objective(projected),objective(delta)+1e-9)
        self.assertEqual(report['representer_rank'],4)

    def test_duplicate_and_nearly_collinear_edit_rows_keep_feasible_span(self):
        p=np.array([[1.,0,0,0],[2.,0,0,0]]);e=np.array([[0.,1.,1.,0],[0.,1.,1.+1e-8,0],[0.,1.,1.,0]])
        t,r=basis(p,e,np.eye(4)[:2]);self.assertEqual(r['protected_rank'],1);self.assertEqual(r['representer_rank'],2)
        np.testing.assert_allclose(p@t,0,atol=1e-12)
        # The existing feasible rank-one key must be exactly representable.
        u=np.array([0.,.5,.5,0]);g=np.diag([501.,501.,1.,1.]);np.testing.assert_allclose(t@(t.T@g@u),u,atol=1e-8)

    def test_rejects_zero_edit_span_full_protection_nonfinite_and_resource_caps(self):
        for p,e,c in [(np.eye(3),np.ones((1,3)),np.ones((1,3))),(np.array([[1.,0]]),np.array([[2.,0]]),np.ones((1,2))),(np.ones((1,2)),np.ones((1,2)),np.zeros((1,2))),(np.ones((1,2)),np.full((1,2),np.nan),np.ones((1,2))),(np.ones((1,2)),np.ones((17,2)),np.ones((1,2)))]:
            with self.assertRaises(ValueError):basis(p,e,c)

    def test_joint_matrix_can_avoid_unnecessary_shared_response(self):
        from experiments.readout_margin_qp import solve
        protected=np.array([[1.,0.,0.]]);edits=np.array([[0.,1.,0.],[0.,0.,1.]])
        t,_=basis(protected,edits,np.eye(3));r=edits@t;old_delta=np.array([[0.,1.,1.],[0.,2.,2.]])
        g=np.eye(3)*(1+1000/3);witness=old_delta@g@t
        constraints=[(np.array([1.,0.]),r[0],1.),(np.array([0.,1.]),r[1],2.)]
        def oracle(d):
            i=int(np.argmax([b-float(l@d@x) for l,x,b in constraints]));l,x,b=constraints[i]
            return {'key':i,'left':l,'right':x,'bound':b}
        d,proof=solve(np.eye(2),np.eye(2),witness,oracle);delta=d@t.T
        np.testing.assert_allclose(delta,[[0.,1.,0.],[0.,0.,2.]],atol=1e-12)
        self.assertLessEqual(proof['objective'],.500000001*proof['feasible_witness_objective'])
