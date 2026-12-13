import math
import unittest
import numpy as np
from experiments.swiglu_input_geometry import normalized_inputs,reconstruct,authorized_source_cases,parent_prefix_bytes


class SwiGLUInputGeometryTests(unittest.TestCase):
    def test_free_reference_is_cropped_only_on_identical_incoming_prefix(self):
        run={'n_predict':0,'prompt_token_ids':[5],'replay_token_ids':[7],'tokenizer':{'vocab_size':10}}
        frames=[{'event':'logits','input_position':0,'input_token_id':5,'phase':'prefill'},
                {'event':'logits','input_position':1,'input_token_id':7,'phase':'decode'}]
        source=[run,*frames]
        parent=[{**run,'n_predict':64,'replay_token_ids':[]},*frames,
                {'event':'token','token_id':7},{'event':'token','token_id':8},
                {'event':'logits','input_position':2,'input_token_id':8,'phase':'decode'}]
        self.assertEqual(parent_prefix_bytes(source,parent),80)
        parent[-3]={'event':'token','token_id':9}
        with self.assertRaises(ValueError):parent_prefix_bytes(source,parent)

    def test_unfitted_metal_validation_never_becomes_source_input(self):
        source={'trace_file':'source'};unfitted={'trace_file':'unfittedMetal'};origins=[{'trace':'source','frame':0}]
        self.assertEqual(authorized_source_cases([source,unfitted],origins),[source])
        for cases in ([unfitted],[source,source]):
            with self.assertRaises(ValueError):authorized_source_cases(cases,origins)

    def test_rms_then_weight_not_weight_then_rms(self):
        r=np.array([[3.,4.],[-2.,1.]]);w=np.array([2.,.5]);eps=.01
        actual=normalized_inputs(r,w,eps)
        for i,row in enumerate(r):
            for j,value in enumerate(row):self.assertAlmostEqual(actual[i,j],float(value)*w[j]/math.sqrt(sum(float(x)**2 for x in row)/2+eps))
        self.assertFalse(np.allclose(actual,(r*w)/np.sqrt(np.mean((r*w)**2,axis=1,keepdims=True)+eps)))

    def test_stable_negative_and_positive_silu_and_zero_neurons(self):
        h=np.array([[1.],[2.]])
        gate=np.array([[-1000.],[1000.],[0.],[1.]])
        up=np.array([[1.],[1.],[0.],[2.]])
        with np.errstate(over='raise',invalid='raise'):
            result=reconstruct(h,gate,up)
        self.assertTrue(np.isfinite(result).all());self.assertEqual(result[0,0],0.)
        self.assertEqual(result[0,1],1000.);self.assertEqual(result[0,2],0.)
        self.assertAlmostEqual(result[0,3],2/(1+math.exp(-1)))

    def test_source_data_unchanged(self):
        r=np.array([[1.,2.]]);w=np.array([1.,2.]);old=r.copy();h=normalized_inputs(r,w,1e-6)
        g=np.eye(2);before=g.copy();reconstruct(h,g,g)
        np.testing.assert_array_equal(r,old);np.testing.assert_array_equal(g,before)

    def test_finite_shape_and_budget_guards(self):
        for residual,weights,epsilon in [([[1.,2.]],[1.],1e-6),([[np.nan]],[1.],1e-6),([[1.]],[1.],0),
            ([[1.]],[1.],float('inf')),([[1.]]*513,[1.],1e-6)]:
            with self.assertRaises(ValueError):normalized_inputs(residual,weights,epsilon)
        for g,u in [([[1.]],[[1.,2.]]),([[np.nan]],[[1.]]),([[1.,2.]],[[1.,2.]])]:
            with self.assertRaises(ValueError):reconstruct([[1.]],g,u)


if __name__=='__main__':unittest.main()
