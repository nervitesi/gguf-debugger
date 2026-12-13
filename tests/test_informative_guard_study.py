import unittest
from experiments.informative_guard_study import fresh_tasks,oracle
from experiments.audit_python_development import cpython
from gguf_debugger.python_cases import evaluate_python_cases


class InformativeGuardStudyTests(unittest.TestCase):
    def test_fresh80_reference_cases_and_typed_oracles(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),10);count=0
        for task in tasks:
            primary=evaluate_python_cases(task['prefix'],task['reference'],task['name'],task['arguments'],task['examples']);self.assertTrue(primary['passed'])
            examples=task['examples']+task['stress_examples'];checked=cpython({'evaluation':{'status':'unsupported','extracted_code':task['prefix']+task['reference']}},{**task,'examples':examples})
            self.assertEqual(checked['status'],'pass');count+=len(checked['examples'])
        self.assertEqual(count,80)

    def test_signed_rounding_and_strict_guards_include_zero(self):
        for n in (-2**160-1,-41,0,41,2**160+1):
            for d in (-7,-1,1,7):
                self.assertEqual(oracle('floor',[n,d]),n//d)
                self.assertEqual(oracle('ceil',[n,d]),-(-n//d))
                self.assertEqual(oracle('trunc',[n,d]),(abs(n)//abs(d))*(1 if (n<0)==(d<0) else -1))
        self.assertEqual(oracle('negative_floor',[0,-7]),29)
        self.assertEqual(oracle('positive_ceil',[0,-7]),-31)
        self.assertIs(oracle('negative',[0]),False)
        self.assertIs(oracle('nonpositive',[0]),True)
        with self.assertRaises(ValueError):oracle('unknown',[1])

    def test_fast_independent_greedy_auditor_checks_values_sequence_and_raw_pieces(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from experiments import audit_informative_guard as audit
        from gguf_debugger.provenance import source_stat
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);model=folder/'m.gguf';model.write_bytes(b'fixture')
            file=folder/'free.jsonl';run={'event':'run','source_files':[{'path':str(model),'stat':source_stat(model)}],'n_predict':64,'replay_token_ids':[],'adapter_files':[],'tokenizer':{'vocab_size':3},'prompt_token_ids':[2]}
            events=[run,{'event':'logits','offset_bytes':0,'input_position':0,'input_token_id':2},{'event':'token','token_id':1,'piece_bytes':[120],'is_eog':False},{'event':'summary','status':'completed'}]
            file.write_text('\n'.join(json.dumps(v) for v in events));data=Path(str(file)+'.logits.bin');np.asarray([0,2,1],dtype='<f4').tofile(data)
            rec={'trace':str(file),'token_ids':[1],'completion':'x','completion_hex':'78'}
            self.assertEqual(audit.greedy(rec,model),(1,(2,)))
            np.asarray([3,2,1],dtype='<f4').tofile(data)
            with self.assertRaises(AssertionError):audit.greedy(rec,model)
            np.asarray([0,2,float('nan')],dtype='<f4').tofile(data)
            with self.assertRaises(AssertionError):audit.greedy(rec,model)
            np.asarray([0,2,1],dtype='<f4').tofile(data);events[1]['input_token_id']=0;file.write_text('\n'.join(json.dumps(v) for v in events))
            with self.assertRaises(AssertionError):audit.greedy(rec,model)
