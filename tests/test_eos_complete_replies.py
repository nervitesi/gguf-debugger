import unittest
import numpy as np
from experiments.eos_complete_replies import shared_prefix_logits,same_reply


class CompleteEOSReplyTests(unittest.TestCase):
    def test_first_EOS_fork_checks_all_shared_inputs_and_ignores_changed_history(self):
        before=np.arange(12,dtype='<f4').reshape(3,4);after=before.copy();after[1,3]+=20;after[2,:]+=99
        result=shared_prefix_logits([0,1,2],[0,3,1],before.tobytes(),after.tobytes(),vocab=4,eos=3)
        self.assertEqual(result['shared_input_prediction_rows'],2);self.assertEqual(result['first_fork'],{'frame':1,'before':1,'after':3})

    def test_nonEOS_difference_or_fork_rejected(self):
        before=np.arange(8,dtype='<f4').reshape(2,4);after=before.copy();after[1,1]+=1
        with self.assertRaises(ValueError):shared_prefix_logits([0,1],[0,3],before.tobytes(),after.tobytes(),vocab=4,eos=3)
        with self.assertRaises(ValueError):shared_prefix_logits([0,1],[0,2],before.tobytes(),before.tobytes(),vocab=4,eos=3)

    def test_exact_reply_includes_terminal_token_and_stop(self):
        a={'token_ids':[1,3],'completion_hex':'61','stop_reason':'eog'}
        self.assertTrue(same_reply(a,a.copy()))
        for key,value in [('token_ids',[1]),('completion_hex','62'),('stop_reason','n_predict')]:
            self.assertFalse(same_reply(a,{**a,key:value}))

    def test_empty_truncated_or_nonfinite_rejected(self):
        with self.assertRaises(ValueError):shared_prefix_logits([],[],b'',b'',vocab=4,eos=3)
        a=np.array([0,1,2,float('nan')],dtype='<f4').tobytes()
        with self.assertRaises(ValueError):shared_prefix_logits([1],[1],a,a,vocab=4,eos=3)
        with self.assertRaises(ValueError):shared_prefix_logits([1],[1],a,a[:4],vocab=4,eos=3)
