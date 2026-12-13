import unittest
import numpy as np
from research.ternary2.selection import choose
from research.ternary2.design import cases
from research.e2.score import assess
class Selection(unittest.TestCase):
    def test_greedy_matches_explicit_objective(self):
        rng=np.random.default_rng(42)
        e=rng.normal(size=(5,7)); x=rng.normal(size=(18,7)); u=rng.normal(size=(3,5))
        for directions in (None,u):
            m=np.eye(5)
            if directions is not None:
                z=u/np.linalg.norm(u,axis=1)[:,None]; m+=10*z.T@z/len(z)
            remaining=e.copy(); expected=[]
            for k in range(4):
                costs=[]
                for i in range(7):
                    if i in expected: costs.append(np.inf); continue
                    trial=remaining.copy(); trial[:,i]=0
                    y=x@trial.T
                    costs.append(np.sum((y@m)*y))
                idx=int(np.argmin(costs));expected.append(idx);remaining[:,idx]=0
            self.assertEqual(choose(e,x,4,directions).tolist(),expected)
    def test_ties_and_full_restoration(self):
        self.assertEqual(choose(np.zeros((2,4)),np.ones((3,4)),4).tolist(),[0,1,2,3])
    def test_oracles_and_partitions(self):
        prompts=set()
        for split,n in [('calibration',24),('development',12),('test',24)]:
            self.assertEqual(len(cases(split)),n)
            for v in cases(split):
                self.assertNotIn(v['prompt'],prompts);prompts.add(v['prompt'])
                self.assertTrue(assess(v,v['ref'],True)['ok'],v['id'])
    def test_published_audit_and_tampered_grade(self):
        from research.ternary2.verify import verify
        from research.ternary2 import audit
        from unittest.mock import patch
        self.assertTrue(verify())
        original=audit.read
        def changed(path):
            doc=original(path)
            if str(path).endswith('test-cpu-original.json'):
                doc['rows'][0]['grade']['ok']=not doc['rows'][0]['grade']['ok']
            return doc
        with patch.object(audit,'read',side_effect=changed),self.assertRaises(ValueError):
            audit.run()
