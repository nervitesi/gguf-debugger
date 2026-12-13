"""Synthetic recordings test consistency guards; they are not native attestation."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
from fixture_gguf import write_tiny_llama,_tiny_llama,make_gguf
from gguf_debugger.provenance import source_stat
from gguf_debugger.trace_python import evaluate_trace_cases,_piece,_byte_decoder
from gguf_debugger.token_continuation import _publish


class TracePythonTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.model=write_tiny_llama(self.root/'tiny.gguf');self.path=self.root/'free.jsonl'
        self.prefix='def f(n):\n    return n';self.examples=[{'arguments':[n],'expected':n<=0} for n in (-1,0,1)]
        self.make(' <= 0')

    def allowed(self,path):
        p=Path(path).resolve(strict=True)
        if not p.is_file() or not p.is_relative_to(self.root):raise ValueError('outside roots')
        return p

    def make(self,completion,eog=True):
        prompt=[1]+[b+4 for b in self.prefix.encode()];ids=[b+4 for b in completion.encode()]+([2] if eog else [])
        self.events=[{'event':'run','source_files':[{'path':str(self.model),'stat':source_stat(self.model),'size_bytes':self.model.stat().st_size}],
            'tokenizer':{'model':'llama','vocab_size':260},'n_predict':len(ids),'sampling':'greedy_argmax','prompt_token_ids':prompt,
            'prompt_token_count':len(prompt),'ctx_size':512,'logits_file':self.path.name+'.logits.bin','tensor_data_byte_order':'little'}]
        rows=[]
        for i,t in enumerate(ids):
            row=[-5.]*260;row[t]=5.;rows.extend(row)
            self.events += [{'event':'logits','phase':'prefill' if i==0 else 'decode','input_position':len(prompt)-1+i,
                'input_token_id':prompt[-1] if i==0 else ids[i-1],'offset_bytes':i*260*4,'vocab_size':260},
                {'event':'token','token_id':t,'is_eog':t==2,'phase':'generation','position':len(prompt)+i,'logit':5.,'piece_bytes':list(b'</s>' if t==2 else bytes([t-4]))}]
        self.events.append({'event':'summary','status':'completed','generated_tokens':len(ids),'replayed_tokens':0,'stop_reason':'eog' if eog else 'token_limit'})
        Path(str(self.path)+'.logits.bin').write_bytes(struct.pack('<'+'f'*len(rows),*rows));self.write()

    def write(self):self.path.write_text(''.join(json.dumps(e)+'\n' for e in self.events))
    def check(self,**kw):return evaluate_trace_cases(self.path,self.prefix,'f',['n'],self.examples,self.allowed,**kw)

    def test_real_prefix_and_vocabulary_bytes_are_bound_and_receipt_is_persisted(self):
        out=self.root/'proof.json';r=self.check(output=out)
        self.assertEqual(r['evaluation']['status'],'pass');self.assertEqual(r,json.loads(out.read_text()))
        self.assertEqual(r['completion'],' <= 0');self.assertTrue(r['ended_on_EOG']);self.assertEqual(len(r['file_bindings']),3)
        self.assertFalse(r['native_runtime_attested']);self.assertFalse(r['new_native_execution'])
        with self.assertRaises(FileExistsError):self.check(output=out)

    def test_matching_reference_first_token_can_fail_function_and_alternative_can_pass(self):
        self.make(' < 0');r=self.check(reference_next_token_id=ord(' ')+4)
        self.assertTrue(r['reference_next_token_match']);self.assertTrue(r['confirmed_function_failure_within_recorded_budget'])
        self.make(' < 1');r=self.check(reference_next_token_id=ord('<')+4)
        self.assertFalse(r['reference_next_token_match']);self.assertTrue(r['all_declared_examples_passed'])

    def test_unknown_invalid_and_budget_stop_are_distinct(self):
        self.make('.unknown()');r=self.check();self.assertIsNone(r['all_declared_examples_passed']);self.assertFalse(r['confirmed_function_failure_within_recorded_budget'])
        self.make(' <',eog=False);r=self.check();self.assertEqual(r['evaluation']['status'],'invalid_python');self.assertTrue(r['confirmed_function_failure_within_recorded_budget'])
        self.make(' <= 0',eog=False);self.assertTrue(self.check()['all_declared_examples_passed'])

    def test_wrong_prefix_and_bytes_rejected(self):
        self.prefix='def f(n):\n    return m'
        with self.assertRaisesRegex(ValueError,'prefix'):self.check()
        self.prefix='def f(n):\n    return n';self.events[2]['piece_bytes']=[33];self.write()
        with self.assertRaisesRegex(ValueError,'bytes'):self.check()

    def test_passive_single_model_generation_required(self):
        for key,value in [('interactive',True),('replay_token_ids',[3]),('adapter_files',['x']),('gate_key_execution',True),('sampling','random')]:
            with self.subTest(key=key):
                self.make(' <= 0');self.events[0][key]=value;self.write()
                with self.assertRaises(ValueError):self.check()
        self.make(' <= 0');self.events.insert(1,{'event':'debug_edit'});self.write()
        with self.assertRaises(ValueError):self.check()

    def test_bad_token_sequence_and_logits_metadata_rejected(self):
        for index,key,value in [(2,'position',0),(2,'is_eog',True),(1,'input_token_id',0),(1,'offset_bytes',True),(2,'logit',4.),(-1,'stop_reason','token_limit'),(-1,'generated_tokens',True)]:
            with self.subTest(key=key):
                self.make(' <= 0');self.events[index][key]=value;self.write()
                with self.assertRaises(ValueError):self.check()

    def test_finite_full_row_and_actual_greedy_required(self):
        side=Path(str(self.path)+'.logits.bin')
        for value in (float('nan'),6.):
            self.make(' <= 0')
            with side.open('r+b') as f:f.write(struct.pack('<f',value))
            with self.assertRaises(ValueError):self.check()
        self.make(' <= 0');side.write_bytes(side.read_bytes()+b'\0'*4)
        with self.assertRaises(ValueError):self.check()

    def test_bad_eog_bytes_and_metadata_rejected(self):
        self.events[-2]['piece_bytes']=[];self.write()
        with self.assertRaisesRegex(ValueError,'bytes'):self.check()
        self.make(' <= 0');self.events[-2]['is_eog']=False;self.write()
        with self.assertRaisesRegex(ValueError,'EOG'):self.check()

    def test_stale_model_trace_and_symlink_sidecar_rejected(self):
        with self.model.open('r+b') as f:f.seek(-1,2);f.write(b'X')
        with self.assertRaisesRegex(ValueError,'identity'):self.check()
        self.model=write_tiny_llama(self.model);self.make(' <= 0');self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,'Incomplete'):self.check()
        self.make(' <= 0');side=Path(str(self.path)+'.logits.bin');other=self.root/'rows';side.rename(other);side.symlink_to(other)
        with self.assertRaisesRegex(ValueError,'non-symlink'):self.check()

    def test_publication_rechecks_binding_and_removes_temporary(self):
        out=self.root/'proof.json'
        def corrupt(path,result,verify):
            self.path.write_bytes(self.path.read_bytes()+b' ')
            return _publish(path,result,verify)
        with mock.patch('gguf_debugger.trace_python._publish',side_effect=corrupt):
            with self.assertRaisesRegex(ValueError,'changed'):self.check(output=out)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.*.tmp')))

    def test_alias_retarget_rejected_before_publication(self):
        alias=self.root/'alias.jsonl';alias.symlink_to(self.path);other=self.root/'other.jsonl';other.write_bytes(self.path.read_bytes())
        def retarget(path,result,verify):
            alias.unlink();alias.symlink_to(other);return _publish(path,result,verify)
        with mock.patch('gguf_debugger.trace_python._publish',side_effect=retarget):
            with self.assertRaisesRegex(ValueError,'resolution changed'):
                evaluate_trace_cases(alias,self.prefix,'f',['n'],self.examples,self.allowed,output=self.root/'proof.json')
        self.assertFalse((self.root/'proof.json').exists())

    def test_late_dependency_mutation_is_caught(self):
        from gguf_debugger.trace_python import sha
        calls=0
        def mutate(path):
            nonlocal calls
            h=sha(path);calls+=1
            if calls==3:self.path.write_bytes(self.path.read_bytes()+b' ')
            return h
        with mock.patch('gguf_debugger.trace_python.sha',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'dependency changed'):self.check()

    def test_bpe_all_bytes_and_spm_control_decoding(self):
        decoder=_byte_decoder();text=''.join(next(c for c,b in decoder.items() if b==i) for i in range(256))
        self.assertEqual(_piece(text,1,'gpt2',decoder),bytes(range(256)))
        self.assertEqual(_piece('▁test',1,'llama',decoder),b' test')
        self.assertEqual(_piece('<|im_end|>',1,'gpt2',decoder),b'<|im_end|>')
        self.assertEqual(_piece('<0xFF>',6,'llama',decoder),b'\xff')

    def test_explicit_eos_required_instead_of_native_defaults(self):
        tensors,metadata=_tiny_llama()
        metadata=[v for v in metadata if v[0]!='tokenizer.ggml.eos_token_id']
        make_gguf(tensors,metadata).write(self.model);self.make(' <= 0')
        with self.assertRaisesRegex(ValueError,'Explicit EOS'):self.check()

    def test_global_eog_override_markers_rejected_even_if_not_generated(self):
        for marker in ('<|return|>','<|call|>','<|calls|>','<|flush|>','<|tool_response>','<|plamo:eos|>','<rfl:parameter name="'):
            with self.subTest(marker=marker):
                tensors,metadata=_tiny_llama()
                for key,kind,value in metadata:
                    if key=='tokenizer.ggml.tokens':value[1][-1]=marker
                make_gguf(tensors,metadata).write(self.model);self.make(' <= 0')
                with self.assertRaisesRegex(ValueError,'vocabulary-wide'):self.check()
