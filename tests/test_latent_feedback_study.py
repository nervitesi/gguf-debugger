import copy
import unittest
import numpy as np
from experiments.latent_feedback_study import inspect_case,CONDITIONS


class LatentFeedbackStudyTests(unittest.TestCase):
    def case(self,mode='hidden',k=2):
        request={'id':'x','mode':mode,'latent_steps':k,'latent_boundary':'before_assistant_code'}
        states=[];events=[];last=[1.,2.]
        for i in range(k):
            start=len(states)*4;a=[0.,0.] if mode=='zero' else last;states.extend(a);states.extend([float(i+3),float(i+4)])
            events.append({'step':i,'input_position':2+i,'sampled_token_ids':[],
                'input_state_offset_bytes':start,'output_state_offset_bytes':start+8});last=[float(i+3),float(i+4)]
        offset=len(states)*4;states.extend([1.,2.])
        record={'status':'completed','id':'x','mode':mode,'latent_steps':k,'latent':events,'latent_token_sampling_calls':0,'latent_KV_positions':k,
            'latent_boundary':'before_assistant_code','prompt_token_ids':[1,2,3],'latent_split_token_index':2,
            'supplied_suffix_token_count':1 if k else 0,'stop_reason':'eog',
            'visible':[{'token_id':1,'is_eog':True,'piece_bytes':[],'logits_offset_bytes':0,'hidden_offset_bytes':offset,'prediction_input_position':2+k}]}
        return record,request,np.array([0.,3.,1.],dtype='<f4'),np.array(states,dtype='<f4')

    def test_true_continuous_chain_has_no_latent_sampled_tokens(self):
        r,q,l,h=self.case();ids,text=inspect_case(r,q,l,h,2,3,32)
        self.assertEqual(ids,[1]);self.assertEqual(text,'')
        r['latent'][1]['sampled_token_ids']=[2]
        with self.assertRaises(AssertionError):inspect_case(r,q,l,h,2,3,32)

    def test_rejects_broken_state_feedback_and_position(self):
        r,q,l,h=self.case();h[4]+=1
        with self.assertRaises(AssertionError):inspect_case(r,q,l,h,2,3,32)
        r,q,l,h=self.case();r['latent'][0]['input_position']+=1
        with self.assertRaises(AssertionError):inspect_case(r,q,l,h,2,3,32)

    def test_placebo_requires_zero_input_every_step(self):
        r,q,l,h=self.case('zero');inspect_case(r,q,l,h,2,3,32);h[0]=.01
        with self.assertRaises(AssertionError):inspect_case(r,q,l,h,2,3,32)

    def test_greedy_choice_finite_and_sidecar_bounds_checked(self):
        for alteration in ('wrong_id','nan','out_of_bounds'):
            r,q,l,h=self.case()
            if alteration=='wrong_id':r['visible'][0]['token_id']=0
            elif alteration=='nan':l[2]=np.nan
            else:r['latent'][0]['output_state_offset_bytes']=10000
            with self.subTest(alteration=alteration),self.assertRaises(AssertionError):inspect_case(r,q,l,h,2,3,32)

    def test_zero_step_capture_and_condition_set(self):
        r,q,l,h=self.case('capture',0);inspect_case(r,q,l,h,2,3,32)
        self.assertEqual([k for _,mode,k in CONDITIONS if mode=='hidden'],[1,2,4])
        self.assertIn(('zero2','zero',2),CONDITIONS)


if __name__=='__main__':unittest.main()
