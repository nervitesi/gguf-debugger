import asyncio
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

from fixture_gguf import _tiny_llama,make_gguf
from gguf_debugger.half_ffn import plan_half_ffn,export_half_ffn
from gguf_debugger.provenance import source_stat
from gguf_debugger.reader import GGUF


class HalfFFNTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        tensors,metadata=_tiny_llama();converted=[]
        for t in tensors:
            if t.name=='blk.0.ffn_down.weight':t=replace(t,kind=1,payload=struct.pack('<2048e',.25,*([0]*2047)))
            if t.name=='output.weight':
                values=[0.]*8320;values[2*32]=1;t=replace(t,payload=struct.pack('<8320f',*values))
            converted.append(t)
        self.source=make_gguf(converted,metadata).write(self.root/'source.gguf')
        with GGUF(self.source) as m:self.tensors={t['name']:t for t in m.tensors(limit=100)['items']}
        self.weight=1.;self.edit=self.trace('edit',[1]+[0]*63);self.control=self.trace('control',[0,1]+[0]*62)
        self.cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]},
                    {'trace_file':str(self.control),'role':'preserve','target_token_ids':[0]}]

    def allowed(self,p):
        p=Path(p).resolve(strict=True)
        if not p.is_relative_to(self.root):raise ValueError('Outside configured roots')
        return p

    def trace(self,label,x):
        path=self.root/(label+'.jsonl');d=[.25*x[0]]+[0]*31;r=[-1]+[0]*31;y=[a+b for a,b in zip(d,r)]
        h=[v/math.sqrt(sum(z*z for z in y)/32+1e-5) for v in y];records=[];payload=bytearray()
        specs=[('ffn_inp-0','ADD',r,1,[]),('ffn_swiglu-0','GLU',x,2,[]),
            ('ffn_out-0','MUL_MAT',d,3,[{'name':'blk.0.ffn_down.weight','source_index':0,'tensor_id':4},
                {'name':'ffn_swiglu-0','source_index':1,'tensor_id':2}]),
            ('l_out-0','ADD',y,5,[{'name':'ffn_out-0','source_index':0,'tensor_id':3},{'name':'ffn_inp-0','source_index':1,'tensor_id':1}]),
            ('result_norm','MUL',h,6,[])]
        for name,op,v,identity,sources in specs:
            raw=struct.pack('<'+str(len(v))+'f',*v);records.append({'event':'tensor','run_id':label,'name':name,'op':op,
                'shape':[len(v),1,1,1],'tensor_id':identity,'sources':sources,'phase':'prefill','token_position_start':0,
                'token_position_end_exclusive':1,'dtype':'f32','capture_partial':False,'capture_layout':'ggml_logical_axis_0_fastest',
                'captured_bytes':len(raw),'total_elements':len(v),'data_file':path.name+'.data.bin','data_offset_bytes':len(payload)})
            payload+=raw
        run={'event':'run','run_id':label,'n_predict':0,'interactive':False,'prompt_token_ids':[4],'prompt_token_count':1,
            'replay_token_ids':[],'tokenizer':{'vocab_size':260},'tensor_data_byte_order':'little','adapter_files':[],
            'source_files':[{'path':str(self.source),'stat':source_stat(self.source),'size_bytes':self.source.stat().st_size}],
            'logits_file':path.name+'.logits.bin','eos_token_id':2,'eot_token_id':-1}
        frame={'event':'logits','phase':'prefill','input_position':0,'input_token_id':4,'offset_bytes':0,'vocab_size':260}
        path.write_text(''.join(json.dumps(e)+'\n' for e in [run,*records,frame,{'event':'summary','status':'completed'}]))
        Path(str(path)+'.data.bin').write_bytes(payload);z=[0.]*260;z[2]=h[0]*self.weight
        Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f',*z));return path

    def plan(self,**kw):return plan_half_ffn(self.cases,self.root/'plan.json',self.allowed,column_count=2,**kw)

    def test_exact_half_plan_export_and_unowned_bytes(self):
        r=self.plan();self.assertFalse(r['native_effect_verified']);self.assertGreaterEqual(r['min_pre_RMS_target_gap'],1.)
        e=export_half_ffn(r['recording_file'],self.root/'new.gguf',self.allowed);self.assertEqual(e['sha256'],r['candidate_sha256'])
        a=self.source.read_bytes();b=Path(e['file']).read_bytes();offset=self.tensors['blk.0.ffn_down.weight']['file_offset']
        self.assertNotEqual(a,b);self.assertEqual(a[:offset],b[:offset]);self.assertEqual(a[offset+4:],b[offset+4:])
        self.assertEqual(struct.unpack_from('<e',b,offset)[0],3.)

    def test_tampered_factors_and_invisible_sidecar_change_rejected(self):
        r=self.plan();path=Path(r['recording_file']);original=path.read_text();a=json.loads(original);a['factors'][0]['solution'][0]+=.001
        path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'recomputed'):export_half_ffn(path,self.root/'bad.gguf',self.allowed)
        path.write_text(original);sidecar=Path(str(self.control)+'.data.bin');sidecar.write_bytes(sidecar.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'recomputed'):export_half_ffn(path,self.root/'changed.gguf',self.allowed)
        self.assertFalse((self.root/'changed.gguf').exists())

    def test_source_change_overwrite_and_existing_destination_rejected(self):
        r=self.plan()
        with self.assertRaisesRegex(ValueError,'source overwrite'):export_half_ffn(r['recording_file'],self.source,self.allowed)
        target=self.root/'exists.gguf';target.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):export_half_ffn(r['recording_file'],target,self.allowed)
        self.assertEqual(target.read_bytes(),b'keep')
        with self.source.open('r+b') as f:f.seek(self.tensors['blk.0.attn_q.weight']['file_offset']);f.write(struct.pack('<f',1))
        with self.assertRaisesRegex(ValueError,'Source changed'):export_half_ffn(r['recording_file'],self.root/'stale.gguf',self.allowed)

    def test_conflicts_and_delta_bound_rejected(self):
        with self.assertRaisesRegex(ValueError,'Incompatible'):
            plan_half_ffn([self.cases[0],{'trace_file':str(self.edit),'role':'preserve'}],self.root/'bad.json',self.allowed,column_count=2)
        with self.assertRaisesRegex(ValueError,'L2 bound'):self.plan(max_delta_l2=.001)

    def test_bad_graph_and_target_prefix_rejected(self):
        with self.assertRaisesRegex(ValueError,'every recorded fixed prefix'):
            plan_half_ffn([self.cases[0]|{'target_token_ids':[2,2]}],self.root/'bad.json',self.allowed,column_count=2)
        rows=[json.loads(s) for s in self.edit.read_text().splitlines()];next(e for e in rows if e.get('name')=='ffn_out-0')['sources'][1]['tensor_id']=999
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in rows))
        with self.assertRaisesRegex(ValueError,'dependency'):self.plan()

    def test_source_full_readout_tampering_rejected(self):
        # A low-ranked row is absent from a top-k-only check; the complete
        # vocabulary source reconstruction must still reject its corruption.
        path=Path(str(self.edit)+'.logits.bin');raw=bytearray(path.read_bytes());struct.pack_into('<f',raw,259*4,-.1);path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'full source readout reconstruction'):self.plan()

    def test_stored_half_rounding_must_preserve_controls(self):
        self.weight=1000.
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+2*32*4);f.write(struct.pack('<f',self.weight))
        self.edit=self.trace('edit',[1,.25]+[0]*62);self.control=self.trace('control',[1,.1]+[0]*62)
        with self.assertRaisesRegex(ValueError,'protected full-vocabulary logits gate'):self.plan()
        self.assertFalse((self.root/'plan.json').exists())

    def test_invalid_bounds_and_missing_dependency_rejected(self):
        for changes in ({'score_gap':float('nan')},{'max_delta_l2':101.}):
            with self.assertRaises(ValueError):self.plan(**changes)
        with self.assertRaises(ValueError):plan_half_ffn(self.cases*7,self.root/'bad.json',self.allowed)
        with mock.patch.dict(sys.modules,{'numpy':None}):
            with self.assertRaisesRegex(ValueError,'optional numerics'):self.plan()

    def test_discarded_prefill_microbatch_is_distinct_from_extra_decode(self):
        rows=[json.loads(s) for s in self.edit.read_text().splitlines()];run=rows[0];run['prompt_token_ids']=[4]*65;run['prompt_token_count']=65
        tensors=[e for e in rows if e['event']=='tensor'];payload=Path(str(self.edit)+'.data.bin').read_bytes();expanded=[run]
        for chunk,(start,end) in enumerate(((0,64),(64,65))):
            for old in tensors:
                e=dict(old);e.update(token_position_start=start,token_position_end_exclusive=end,data_offset_bytes=old['data_offset_bytes']+chunk*len(payload));expanded.append(e)
        frame=next(e for e in rows if e['event']=='logits');frame['input_position']=64;expanded.extend([frame,rows[-1]])
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in expanded));Path(str(self.edit)+'.data.bin').write_bytes(payload*2)
        result=self.plan();full=json.loads(Path(result['recording_file']).read_text())
        self.assertEqual(full['cases'][0]['discarded_prefill_checkpoints'],1);self.assertEqual(result['prediction_points'],2)
        ghost=dict(next(e for e in expanded if e.get('name')=='result_norm'));ghost.update(phase='decode',token_position_start=65,token_position_end_exclusive=66)
        expanded.insert(-1,ghost);self.edit.write_text(''.join(json.dumps(e)+'\n' for e in expanded))
        with self.assertRaisesRegex(ValueError,'Extra non-prefill'):
            plan_half_ffn(self.cases,self.root/'extra.json',self.allowed,column_count=2)

    def test_nonseparating_desired_direction_rejected(self):
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+3*32*4);f.write(struct.pack('<f',2))
        self.edit=self.trace('edit',[1]+[0]*63);self.control=self.trace('control',[0,1]+[0]*62)
        for trace in (self.edit,self.control):
            p=Path(str(trace)+'.logits.bin');raw=bytearray(p.read_bytes());value=struct.unpack_from('<f',raw,2*4)[0];struct.pack_into('<f',raw,3*4,2*value);p.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'does not separate every competitor'):self.plan()

    def test_protected_ids_must_be_actual_source_argmax(self):
        cases=[self.cases[0],self.cases[1]|{'target_token_ids':[2]}]
        with self.assertRaisesRegex(ValueError,'source greedy prefix'):
            plan_half_ffn(cases,self.root/'wrong-control.json',self.allowed,column_count=2)

    def test_ten_trace_cases_fit_existing_total_point_and_numeric_bounds(self):
        r=plan_half_ffn(self.cases*5,self.root/'ten.json',self.allowed,column_count=2)
        self.assertEqual(r['prediction_points'],10)
        self.assertEqual(r['candidate_sha256'],self.plan()['candidate_sha256'])

    def test_actual_mcp_plan_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root)],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();p=await session.call_tool('model_plan_half_ffn_response',{'cases':self.cases,'column_count':2})
                    self.assertFalse(p.isError,p.content);e=await session.call_tool('model_export_half_ffn_response',{'recording_file':p.structuredContent['recording_file']})
                    self.assertFalse(e.isError,e.content);self.assertEqual(e.structuredContent['sha256'],p.structuredContent['candidate_sha256'])
        asyncio.run(run())
