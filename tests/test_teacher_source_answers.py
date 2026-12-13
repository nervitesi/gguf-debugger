import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from experiments.teacher_source_answers import reply_gate,shared_unchanged_logits


class CompleteSourceAnswerGateTests(unittest.TestCase):
    def test_equal_pass_counts_do_not_hide_regressions(self):
        counts,unknowns,ok=reply_gate(['pass','fail'],['fail','pass'],'eog','eog');self.assertFalse(ok);self.assertEqual(counts['regression'],1);self.assertEqual(counts['improvement'],1)

    def test_new_unknown_is_rejected_even_from_prior_failure(self):
        counts,n,ok=reply_gate(['fail','unknown'],['unknown','pass'],'eog','eog');self.assertFalse(ok);self.assertEqual(n,1)

    def test_lost_EOG_and_original_explicit_suffix_failure_are_gates(self):
        self.assertFalse(reply_gate(['pass'],['pass'],'eog','token_limit')[2]);self.assertFalse(reply_gate(['pass'],['pass'],'eog','eog',False)[2])
        self.assertTrue(reply_gate(['pass','fail'],['pass','pass'],'token_limit','eog')[2])

    def test_unknowns_remain_unknown_without_score_inflation(self):
        counts,n,ok=reply_gate(['unknown','pass'],['unknown','pass'],'eog','eog');self.assertEqual(counts,{'unknown':1,'preserved_pass':1});self.assertTrue(ok)
        with self.assertRaises(ValueError):reply_gate(['pass'],[],'eog','eog')

    def test_first_divergent_decision_has_shared_input_and_must_be_compared(self):
        base={'token_ids':[1,2,151645],'trace':'base.jsonl'};new={'token_ids':[1,3,151645],'trace':'new.jsonl'}
        a=np.zeros((3,151936),dtype='<u4');b=a.copy();b[2,9]=1
        header=[{'prompt_token_ids':[4],'n_predict':64}]
        frames=lambda incoming:[{'phase':'prefill' if i==0 else 'decode','input_position':i,'input_token_id':x} for i,x in enumerate(incoming)]
        def mocked(file):return (header,frames([4,1,2]),a.tobytes()) if Path(file).name=='base.jsonl' else (header,frames([4,1,3]),b.tobytes())
        with patch('experiments.teacher_source_answers.trace',side_effect=mocked):self.assertEqual(shared_unchanged_logits(base,new,[1]),2)
        b[1,9]=1
        with patch('experiments.teacher_source_answers.trace',side_effect=mocked),self.assertRaises(AssertionError):shared_unchanged_logits(base,new,[1])
