import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from experiments.greedy_fork_core import load_trajectory,first_fork
from experiments.response_trajectory_study import bind
from gguf_debugger.provenance import source_stat


class GreedyForkTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.model=self.root/'bound-model.bin';self.model.write_bytes(b'bound fixture model')

    def recording(self,name,ids,nonfinite=False):
        path=self.root/(name+'.jsonl');vocab=6;n=len(ids)
        h={'event':'run','n_predict':3,'prompt_token_ids':[3,4],'prompt_token_count':2,'tokenizer':{'vocab_size':vocab},'sampling':'greedy_argmax','interactive':False,
           'tracing_enabled':False,'replay_token_ids':[],'adapter_files':[],'tensor_data_byte_order':'little','logits_file':path.name+'.logits.bin','eos_token_id':2,'eot_token_id':5,
           'source_files':[{'path':str(self.model),'stat':source_stat(self.model),'size_bytes':self.model.stat().st_size}]}
        logits=np.full((n,vocab),-1.,dtype='<f4');events=[h]
        for i,token in enumerate(ids):
            logits[i,token]=4
            events.extend([{'event':'logits','phase':'prefill' if i==0 else 'decode','input_position':1+i,'input_token_id':4 if i==0 else ids[i-1],'offset_bytes':i*vocab*4,'vocab_size':vocab},
                {'event':'token','token_id':token,'is_eog':token in (2,5),'piece_bytes':[65+token],'position':2+i}])
        if nonfinite:logits[-1,-1]=np.nan
        events.append({'event':'summary','status':'completed','generated_tokens':n,'stop_reason':'eog' if ids[-1] in (2,5) else 'token_limit'})
        path.write_text(''.join(json.dumps(e)+'\n' for e in events));Path(str(path)+'.logits.bin').write_bytes(logits.tobytes())
        return path

    def load(self,path):return load_trajectory(path,bind([path,Path(str(path)+'.logits.bin'),self.model]),set())

    def test_nonterminal_pair_order_flip_and_arithmetic_counterfactual(self):
        a=self.load(self.recording('a',[0,2]));b=self.load(self.recording('b',[1,2]));r=first_fork(a,b)
        self.assertEqual(r['category'],'nonEOG_to_nonEOG');self.assertTrue(r['nonEOG_pair_order_flipped'])
        self.assertEqual(r['source_row_with_candidate_declared_EOS_EOT_logits_argmax'],0)
        self.assertLess(r['source_new_minus_old_logit_gap'],0);self.assertGreater(r['candidate_new_minus_old_logit_gap'],0)

    def test_earlier_later_and_alternate_EOG_categories(self):
        a=self.load(self.recording('a',[0,2]));b=self.load(self.recording('b',[2]));c=self.load(self.recording('c',[5]))
        self.assertEqual(first_fork(a,b)['category'],'nonEOG_to_EOG')
        self.assertEqual(first_fork(b,a)['category'],'EOG_to_nonEOG')
        self.assertEqual(first_fork(b,c)['category'],'EOG_to_other_EOG')
        self.assertFalse(first_fork(a,b)['nonEOG_pair_order_flipped'])

    def test_identical_sequences_and_shared_prefix_frame(self):
        a=self.load(self.recording('a',[0,1,2]));b=self.load(self.recording('b',[0,3,2]))
        r=first_fork(a,b);self.assertEqual(r['first_fork_frame'],1);self.assertEqual(r['shared_replay_token_ids'],[0])
        self.assertEqual(first_fork(a,a)['category'],'identical_token_sequence')

    def test_full_vocabulary_and_later_rows_are_validated(self):
        with self.assertRaises(ValueError):self.load(self.recording('a',[0,2],nonfinite=True))
        p=self.recording('b',[0,2]);side=Path(str(p)+'.logits.bin');values=np.frombuffer(side.read_bytes(),dtype='<f4').copy();values[-1]=10;side.write_bytes(values.tobytes())
        with self.assertRaises(ValueError):self.load(p)

    def test_mismatched_context_or_runtime_rejected(self):
        a=self.load(self.recording('a',[0,2]));b=copy.deepcopy(a);b['header']['prompt_token_ids']=[4,3]
        with self.assertRaises(ValueError):first_fork(a,b)
        b=copy.deepcopy(a);b['header']['threads']=99
        with self.assertRaises(ValueError):first_fork(a,b)
        b=copy.deepcopy(a);b['ids']=[1,2];b['rows'][0]['input_token_id']=3
        with self.assertRaises(ValueError):first_fork(a,b)

    def test_bool_token_ids_and_wrong_input_position_rejected(self):
        p=self.recording('a',[0,2]);ev=[json.loads(l) for l in p.read_text().splitlines()];ev[2]['token_id']=False
        p.write_text(''.join(json.dumps(e)+'\n' for e in ev))
        with self.assertRaises(ValueError):self.load(p)
        ev[2]['token_id']=0;ev[1]['input_position']=0;p.write_text(''.join(json.dumps(e)+'\n' for e in ev))
        with self.assertRaises(ValueError):self.load(p)

    def test_interactive_forced_or_postEOG_runs_rejected(self):
        p=self.recording('a',[0,2]);ev=[json.loads(l) for l in p.read_text().splitlines()];ev[0]['interactive']=True
        p.write_text(''.join(json.dumps(e)+'\n' for e in ev))
        with self.assertRaises(ValueError):self.load(p)
        p=self.recording('b',[2,0,1])
        with self.assertRaises(ValueError):self.load(p)

    def test_bindings_truncation_and_sidecar_symlink_rejected(self):
        p=self.recording('a',[0,2]);side=Path(str(p)+'.logits.bin');bindings=bind([p,side,self.model]);side.write_bytes(side.read_bytes()[:-4])
        with self.assertRaises(ValueError):load_trajectory(p,bindings,set())
        with self.assertRaises(ValueError):self.load(p)
        p=self.recording('b',[0,2]);side=Path(str(p)+'.logits.bin');original=side.with_suffix('.saved');side.rename(original);side.symlink_to(original)
        with self.assertRaises(ValueError):self.load(p)

    def test_tie_break_is_lowest_ID_and_terminal_reason_checked(self):
        p=self.recording('a',[1,2]);side=Path(str(p)+'.logits.bin');z=np.frombuffer(side.read_bytes(),dtype='<f4').copy();z[0]=4;side.write_bytes(z.tobytes())
        with self.assertRaises(ValueError):self.load(p)
        p=self.recording('b',[0,2]);ev=[json.loads(l) for l in p.read_text().splitlines()];ev[-1]['stop_reason']='token_limit';p.write_text(''.join(json.dumps(e)+'\n' for e in ev))
        with self.assertRaises(ValueError):self.load(p)
