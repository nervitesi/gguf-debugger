import itertools
import unittest
import numpy as np
from experiments.readout_margin_qp import solve,MarginSolveError


def oracle(constraints):
    def query(d):
        scores=[bound-float(left@d@right) for left,right,bound in constraints]
        i=int(np.argmax(scores));left,right,bound=constraints[i]
        return {'key':i,'left':left,'right':right,'bound':float(bound)}
    return query


class ReadoutMarginQPTests(unittest.TestCase):
    def test_joint_coupled_solution_matches_independent_exhaustive_active_subsets(self):
        c=np.array([[2.,.4],[.4,1.]]);r=np.array([[1.,.25],[.25,1.5]])
        constraints=[(np.array(a),np.array(b),bound) for a,b,bound in [([1.,0.],[1.,0.],1.),([0.,1.],[0.,1.],1.5),([1.,1.],[1.,0.],2.),([1.,-.2],[0.,1.],.5),([0.,1.],[1.,0.],-.5)]]
        d,cert=solve(c,r,np.full((2,2),3.),oracle(constraints))
        # Independently flatten in Fortran order and solve the full Hessian;
        # exhaust all subsets, not the production constraint-generation path.
        h=np.kron(r,c);a=np.array([np.outer(left,right).reshape(-1,order='F') for left,right,_ in constraints]);b=np.array([bound for _,_,bound in constraints]);best=None
        for n in range(len(constraints)+1):
            for subset in itertools.combinations(range(len(constraints)),n):
                if n:
                    aa=a[list(subset)];inv=np.linalg.solve(h,aa.T)
                    try:lam=np.linalg.solve(aa@inv,b[list(subset)])
                    except np.linalg.LinAlgError:continue
                    if np.min(lam)< -1e-9:continue
                    value=inv@lam
                else:value=np.zeros(4)
                if np.min(a@value-b)< -1e-9:continue
                obj=float(value@h@value)
                if best is None or obj<best[0]:best=(obj,value)
        self.assertIsNotNone(best);np.testing.assert_allclose(d.reshape(-1,order='F'),best[1],atol=1e-10)
        self.assertAlmostEqual(cert['objective'],best[0]);self.assertLess(abs(cert['primal_dual_gap']),1e-10)
        self.assertTrue(cert['optimizer_used']);self.assertFalse(cert['classical_training_applied'])

    def test_negative_dual_variable_removes_active_constraint_but_keeps_it_in_oracle(self):
        constraints=[(np.array(a),np.ones(1),b) for a,b in [([10.,0.],10.),([1.,0.],2.),([0.,1.],1.)]]
        d,cert=solve(np.eye(2),np.eye(1),np.array([[3.],[3.]]),oracle(constraints))
        np.testing.assert_allclose(d[:,0],[2.,1.]);self.assertGreaterEqual(cert['active_removals'],1)
        self.assertLessEqual(max(b-float(l@d@r) for l,r,b in constraints),1e-10)

    def test_duplicate_constraints_and_feasible_origin_do_not_require_artificial_rank(self):
        constraints=[(np.ones(1),np.ones(1),2.),(np.ones(1),np.ones(1),2.)]
        d,cert=solve(np.eye(1),np.eye(1),np.array([[3.]]),oracle(constraints));self.assertEqual(d[0,0],2.)
        self.assertEqual(len(cert['active_constraints']),1)
        d,cert=solve(np.eye(1),np.eye(1),np.array([[0.]]),oracle([(np.ones(1),np.ones(1),-1.)]))
        self.assertEqual(d[0,0],0.);self.assertEqual(cert['constraint_additions'],0)

    def test_infeasible_witness_and_resource_exhaustion_refuse_candidate(self):
        constraints=[(np.array([1.,0.]),np.ones(1),2.),(np.array([0.,1.]),np.ones(1),1.)]
        with self.assertRaisesRegex(MarginSolveError,'witness'):solve(np.eye(2),np.eye(1),np.zeros((2,1)),oracle(constraints))
        for limit in ({'max_additions':1},{'max_inner':1},{'max_active':1}):
            with self.assertRaisesRegex(MarginSolveError,'budget'):solve(np.eye(2),np.eye(1),np.full((2,1),3.),oracle(constraints),**limit)

    def test_invalid_metric_or_nonfinite_oracle_never_returns_weights(self):
        q=oracle([(np.ones(1),np.ones(1),1.)])
        for metric in (np.array([[-1.]]),np.array([[float('nan')]])):
            with self.assertRaises(MarginSolveError):solve(metric,np.eye(1),np.ones((1,1)),q)
        with self.assertRaisesRegex(MarginSolveError,'Oracle constraint'):
            solve(np.eye(1),np.eye(1),np.ones((1,1)),lambda d:{'key':0,'left':[float('nan')],'right':[1.],'bound':1.})
        with self.assertRaisesRegex(MarginSolveError,'tolerance'):solve(np.eye(1),np.eye(1),np.ones((1,1)),q,primal_tol=float('nan'))
