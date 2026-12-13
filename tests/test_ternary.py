import unittest
import numpy as np
from research.ternary.study import ternary, columns, restored

class Ternary(unittest.TestCase):
    def test_published_audit(self):
        from research.ternary.audit import audit, read
        self.assertEqual(audit(),read('audit.json'))

    def test_bad_selection_rejected(self):
        import copy
        from unittest.mock import patch
        from research.ternary import audit
        actual=audit.read
        catalog=copy.deepcopy(actual('weights.json'))
        catalog['columns'][0]=catalog['columns'][1]
        with patch.object(audit,'read',side_effect=lambda name:catalog if name=='weights.json' else actual(name)):
            with self.assertRaisesRegex(ValueError,'column selection'):
                audit.audit()

    def test_symbols_and_zero_rows(self):
        w=np.array([[0,0,0],[-3,0,3]],dtype='<f2')
        t,s,a=ternary(w)
        self.assertTrue(np.isfinite(t).all())
        self.assertEqual(set(s.ravel()),{-1,0,1})
        np.testing.assert_array_equal(t,[[0,0,0],[-2,0,2]])
        self.assertEqual(t.dtype,w.dtype)

    def test_activation_selection(self):
        w=np.array([[1.,2.,3.],[2.,3.,4.]])
        t=np.zeros_like(w)
        x=np.array([[100.,1.,0.],[100.,1.,0.]])
        idx,score=columns(w,t,x,1)
        self.assertEqual(idx.tolist(),[0])
        out=restored(w,t,idx)
        np.testing.assert_array_equal(out[:,0],w[:,0])
        np.testing.assert_array_equal(out[:,1:],t[:,1:])
        self.assertLess(np.linalg.norm(x@(out-w).T),np.linalg.norm(x@(t-w).T))
        np.testing.assert_array_equal(t,np.zeros_like(w))

    def test_full_restoration(self):
        w=np.arange(12,dtype='<f2').reshape(3,4)
        t,_,_=ternary(w)
        np.testing.assert_array_equal(restored(w,t,np.arange(4)),w)

    def test_stable_tie(self):
        w=np.ones((2,6))
        idx,_=columns(w,np.zeros_like(w),np.ones((3,6)),3)
        self.assertEqual(idx.tolist(),[0,1,2])
