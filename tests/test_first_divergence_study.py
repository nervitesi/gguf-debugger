import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments import first_divergence_study as study


class FirstDivergenceStudyTests(unittest.TestCase):
    def test_first_difference_including_zero_and_length_only_refusal(self):
        self.assertEqual(study.first_divergence([1,2,3],[1,2,4]),2)
        self.assertEqual(study.first_divergence([1],[2]),0)
        for a,b in [([], [1]),([1],[]),([1],[1]),([1],[1,2])]:
            with self.assertRaises(ValueError):study.first_divergence(a,b)

    def test_actual_loss_contexts_cover_every_example_once_and_share_runs(self):
        base=study.ROOT/'traces/readout-margin/model-v97'
        p=study.read(base/'protocol.json');r=study.read(base/'results.json');loss=study.read(base/'assessment.json')['EVERY_correct_example_lost_by_baseline']['source']
        contexts=study.contexts(p,r,loss)
        self.assertEqual(len(contexts),8);self.assertEqual(sum(len(c['loss_examples']) for c in contexts),12)
        self.assertEqual(sorted({c['frame_index'] for c in contexts}),[0,7,11])
        for c in contexts:
            self.assertEqual(c['common_prefix'],c['candidate_free_record']['token_ids'][:c['frame_index']])
            self.assertNotEqual(c['token_a'],c['token_b'])
            self.assertTrue(all(x['before']['passed'] and not x['candidate']['passed'] for x in c['loss_examples']))
        duplicate={**p,'baselines':{**p['baselines'],'old_ten':p['baselines']['old_ten']*2}}
        with self.assertRaisesRegex(ValueError,'Ambiguous'):study.contexts(duplicate,r,loss)

    def history(self,changed=False,wrong_position=False):
        run={'prompt_token_ids':[9],'tokenizer':{'vocab_size':3},'replay_token_ids':[1]}
        frames=[{'phase':'prefill' if i==0 else 'decode','input_position':i,'input_token_id':9 if i==0 else 1,'vocab_size':3,'offset_bytes':i*12} for i in range(2)]
        old=[dict(f) for f in frames]
        if wrong_position:old[1]['input_position']+=1
        a=np.array([[0,2,1],[0,1,2]],dtype='<f4');b=a.copy()
        if changed:b[1,0]=.1
        return ([run],frames,a.tobytes()),([run],old,b.tobytes())

    def test_historical_prefix_checks_every_row_and_full_vocabulary(self):
        with mock.patch.object(study,'trace',side_effect=self.history()):
            result=study.historical_prefix('new',{'trace':'old','token_ids':[1,2]},1)
        self.assertTrue(result['all_bytes_identical']);self.assertEqual(result['all_common_prefix_rows'],2)
        for options in ({'changed':True},{'wrong_position':True}):
            with mock.patch.object(study,'trace',side_effect=self.history(**options)):
                with self.assertRaises(AssertionError):study.historical_prefix('new',{'trace':'old','token_ids':[1,2]},1)

    def test_independent_contraction_preserves_signed_terms_and_rounding_component(self):
        before=np.zeros((2,3));after=np.array([[1.,-2,0],[0,0,.5]])
        norm=np.array([1.,2.]);head=[np.zeros(2),np.ones(2)];x=np.array([2.,3.,4.])
        # Terms +2,-6,+4 cancel exactly, while declared unrounded factor is +3.
        receipt={'columns':[0,1,2],'factors':[{'target':2,'source_token_id':1,'solution':[1.,0,0],'direction':[1.5,0]}]}
        report={'stored_weight_gap_change':0.,'positive_cell_sum':6.,'negative_cell_sum':-6.}
        with mock.patch.object(study,'trace',return_value=([],[{}],b'')),mock.patch.object(study,'tensor_value',return_value=(b'same',x)):
            r=study.independent({'frame_index':0},'a','b',report,receipt,[before,after],norm,head)
        self.assertEqual(r['independent_stored_contraction'],0);self.assertEqual(r['unrounded_factor_sum'],3)
        self.assertEqual(r['stored_F32_rounding_gap_component'],-3);self.assertFalse(r['new_fit'])

    def test_attempt_or_results_refuse_restart_before_execution(self):
        for name in ('attempt.json','results.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/name).write_text('{}')
                with mock.patch.object(study,'verify'),mock.patch.object(study,'execute',side_effect=AssertionError('must not run')):
                    with self.assertRaisesRegex(ValueError,'restart'):study.run(p)
