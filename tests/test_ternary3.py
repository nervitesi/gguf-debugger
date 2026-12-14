import unittest
import numpy as np
from research.ternary3.sensitivity import basis,derivative,agreement
from research.ternary3.design import cases
from research.e2.score import assess
class Sensitivity(unittest.TestCase):
    def test_linear_response(self):
        q=basis();np.testing.assert_allclose(q.T@q,np.eye(32),atol=1e-14)
        g=np.arange(896)/896;epsilon=.17
        scores=[]
        for column in q.T:
            for sign in (1,-1):scores.append([5+sign*epsilon*(column@g),3])
        np.testing.assert_allclose(derivative(scores,epsilon),q.T@g,atol=1e-13)
    def test_reliability_thresholds(self):
        self.assertTrue(agreement([1,2],[1,2])['ok'])
        self.assertFalse(agreement([1,2],[-1,-2])['ok'])
        self.assertFalse(agreement([1,2],[2,4])['ok'])
        self.assertTrue(agreement([0,0],[0,0])['ok'])
    def test_oracles(self):
        for s in ('calibration','development','test'):
            for v in cases(s):self.assertTrue(assess(v,v['ref'],True)['ok'],v['id'])
    def test_sensitivity_records_and_corruption(self):
        from research.ternary3 import verify
        from unittest.mock import patch
        self.assertTrue(verify.check_sensitivities())
        original=verify.read
        def changed(path):
            doc=original(path)
            if str(path).endswith('sensitivity-rows.json'):
                next(iter(doc.values()))['measure']['scores'][0][0]+=1
            return doc
        with patch.object(verify,'read',side_effect=changed),self.assertRaises(ValueError):
            verify.check_sensitivities()
    def test_published_results_and_corruption(self):
        from research.ternary3.verify import verify
        from research.ternary3 import audit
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
