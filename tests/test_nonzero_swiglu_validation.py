import unittest
from experiments.validate_nonzero_swiglu import key,quality
from gguf_debugger.python_cases import evaluate_python_cases


class NonzeroSwiGLUValidationTests(unittest.TestCase):
    def test_incoming_prefix_key_aligns_free_and_replayed_paths(self):
        replay=[{'prompt_token_ids':[1,2],'replay_token_ids':[3,4],'n_predict':0,'gpu_layers_requested':0}]
        free=[{'prompt_token_ids':[1,2],'replay_token_ids':[],'n_predict':64,'gpu_layers_requested':0},
            {'event':'token','token_id':3},{'event':'token','token_id':4}]
        for i in range(3):self.assertEqual(key(replay,i),key(free,i))
        free[-1]['token_id']=5;self.assertEqual(key(replay,1),key(free,1));self.assertNotEqual(key(replay,2),key(free,2))
        free[0]['gpu_layers_requested']=99;self.assertNotEqual(key(replay,0),key(free,0))

    def test_python_quality_keeps_cutoff_and_stress_separate(self):
        task={'name':'f','arguments':['x'],'examples':[{'arguments':[-2],'expected':2},{'arguments':[0],'expected':0}],
            'stress_examples':[{'arguments':[-2**137],'expected':2**137}]}
        rec={'evaluation':evaluate_python_cases('def f(x):\n    return',' abs(x)','f',['x'],task['examples']),'stop_reason':'token_limit'}
        q=quality(rec,task);self.assertTrue(q['functional']);self.assertFalse(q['functional_and_EOG']);self.assertEqual(q['stress_flags'],['pass'])
        rec['stop_reason']='eog';self.assertTrue(quality(rec,task)['functional_and_EOG'])


if __name__=='__main__':unittest.main()
