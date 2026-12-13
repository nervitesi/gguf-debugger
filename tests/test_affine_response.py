import asyncio
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_llama
from gguf_debugger.reader import GGUF
from gguf_debugger.provenance import source_stat
from gguf_debugger.affine_response import certificate,intersect_argmax,plan_affine_response,export_affine_response


class AffineResponseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.source=write_tiny_llama(self.root/'source.gguf')
        with GGUF(self.source) as model:
            self.tensors={t['name']:t for t in model.tensors(limit=100)['items']}
            self.eps=model._meta_scalar('llama.attention.layer_norm_rms_epsilon')
        with self.source.open('r+b') as f:
            for name,row,col,value in [('token_embd.weight',4,0,1),('token_embd.weight',4,2,1),
                                       ('blk.0.attn_output.weight',1,1,1),('output.weight',0,2,1),
                                       ('output.weight',5,1,2),('output.weight',5,2,-3)]:
                f.seek(self.tensors[name]['file_offset']+4*(row*32+col));f.write(struct.pack('<f',value))
        self.trace=self.make_trace();self.cases=[{'trace_file':str(self.trace),'target_token_ids':[5]}]

    def make_trace(self):
        path=self.root/'source.jsonl';scale=1/math.sqrt(2/32+self.eps)
        y=[1,0,1]+[0]*29;h=[v*scale for v in y];x=h[:]
        records=[];payload=bytearray()
        for name,shape,op,values in [('attn_norm-0',[32,1,1,1],'MUL',x),('kq_soft_max-0',[1,1,4,1],'SOFT_MAX',[1]*4),
                                     ('l_out-0',[32,1,1,1],'ADD',y),('result_norm',[32,1,1,1],'MUL',h)]:
            data=struct.pack('<'+str(len(values))+'f',*values)
            records.append({'event':'tensor','name':name,'op':op,'phase':'prefill','token_position_end_exclusive':1,
                            'dtype':'f32','shape':shape,'capture_partial':False,'capture_layout':'ggml_logical_axis_0_fastest',
                            'captured_bytes':len(data),'data_file':path.name+'.data.bin','data_offset_bytes':len(payload)})
            payload+=data
        run={'event':'run','run_id':'fixture','n_predict':0,'interactive':False,'prompt_token_ids':[4],
             'prompt_token_count':1,'replay_token_ids':[],'tokenizer':{'vocab_size':260},'tensor_data_byte_order':'little',
             'source_files':[{'path':str(self.source),'stat':source_stat(self.source),'size_bytes':self.source.stat().st_size}],
             'logits_file':path.name+'.logits.bin','adapter_files':[],'eos_token_id':2,'eot_token_id':-1}
        frame={'event':'logits','phase':'prefill','input_position':0,'input_token_id':4,'offset_bytes':0,'vocab_size':260}
        path.write_text(''.join(json.dumps(e)+'\n' for e in [run,*records,frame,{'event':'summary','status':'completed'}]))
        Path(str(path)+'.data.bin').write_bytes(payload)
        z=[0.]*260;z[0]=scale;z[5]=-3*scale
        Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f',*z));return path

    def allowed(self,p):
        p=Path(p).resolve(strict=True)
        if not p.is_relative_to(self.root):raise ValueError('Outside roots')
        return p

    def plan(self,**kwargs):
        return plan_affine_response(self.cases,self.root/'plan.json',self.allowed,candidate_columns=[0],**kwargs)

    def test_source_only_interval_and_exact_export(self):
        r=self.plan();s=r['selected']
        self.assertEqual((s['row'],s['column']),(1,0));self.assertGreater(s['after_f32'],0)
        self.assertLess(s['nominal_delta_interval'][0],s['delta_f32']);self.assertLess(s['delta_f32'],s['nominal_delta_interval'][1])
        self.assertFalse(r['reference_model_or_activations_used']);self.assertFalse(r['native_rounding_certified_for_interval'])
        exported=export_affine_response(r['recording_file'],self.root/'new.gguf',self.allowed)
        self.assertTrue(exported['all_other_file_bytes_identical'])
        a=self.source.read_bytes();b=Path(exported['file']).read_bytes();offset=exported['file_offset']
        self.assertEqual(a[:offset],b[:offset]);self.assertEqual(a[offset+4:],b[offset+4:])

    def test_inequality_intersection_independent_examples(self):
        points=[{'target':0,'base_scores':[0,2]},{'target':1,'base_scores':[3,0]}]
        self.assertEqual(intersect_argmax(points,[[1,0],[0,1]],1,10),(4.,10))
        self.assertIsNone(intersect_argmax(points,[[1,0],[0,-1]],1,10))

    def test_certificate_rejects_nonzero_downstream_branch(self):
        with self.source.open('r+b') as f:
            f.seek(self.tensors['blk.0.ffn_down.weight']['file_offset']);f.write(struct.pack('<f',1))
        with self.assertRaisesRegex(ValueError,'Nonzero'):certificate(self.source)

    def test_bad_attention_and_endpoint_fail(self):
        data=Path(str(self.trace)+'.data.bin');original=data.read_bytes();raw=bytearray(original)
        struct.pack_into('<f',raw,128,.5);data.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'uniform'):self.plan()
        data.write_bytes(original)
        raw=bytearray(original);struct.pack_into('<f',raw,128+16,99);data.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'normalization|reconstruction'):self.plan()

    def test_conflicting_targets_and_target_prefix_validation(self):
        with self.assertRaises(ValueError):
            plan_affine_response([*self.cases,{'trace_file':str(self.trace),'target_token_ids':[0]}],self.root/'bad.json',self.allowed,candidate_columns=[0])
        with self.assertRaises(ValueError):
            plan_affine_response([{'trace_file':str(self.trace),'target_token_ids':[5,2]}],self.root/'bad.json',self.allowed)

    def test_tampering_and_overwrite_protection(self):
        r=self.plan();p=Path(r['recording_file']);original=p.read_text();body=json.loads(original);body['selected']['after_f32']=999
        p.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError,'recomputed'):export_affine_response(p,self.root/'bad.gguf',self.allowed)
        p.write_text(original)
        with self.assertRaisesRegex(ValueError,'source overwrite'):export_affine_response(p,self.source,self.allowed)
        target=self.root/'exists.gguf';target.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):export_affine_response(p,target,self.allowed)

    def test_actual_mcp_plan_and_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root)],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    r=await session.call_tool('model_plan_affine_response',{'cases':self.cases,'candidate_columns':[0]})
                    self.assertFalse(r.isError,r.content)
                    e=await session.call_tool('model_export_affine_response',{'recording_file':r.structuredContent['recording_file']})
                    self.assertFalse(e.isError,e.content)
                    self.assertFalse(e.structuredContent['reference_model_or_activations_used'])
        asyncio.run(run())
