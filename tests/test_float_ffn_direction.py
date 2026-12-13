import asyncio
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn


class FloatDirectionTests(unittest.TestCase):
    allowed=fixtures.HalfFFNTests.allowed

    def trace(self,label,x):
        path=fixtures.HalfFFNTests.trace(self,label,x);events=[json.loads(v) for v in path.read_text().splitlines()];data=bytearray(Path(str(path)+'.data.bin').read_bytes());y=[.25*x[0]-1,0.,-10.]+[0.]*29;h=[v/math.sqrt(sum(z*z for z in y)/32+1e-5) for v in y]
        for e in events:
            if e.get('name') in ('ffn_inp-0','l_out-0'):struct.pack_into('<f',data,e['data_offset_bytes']+8,-10.)
            if e.get('name')=='result_norm':struct.pack_into('<32f',data,e['data_offset_bytes'],*h)
        Path(str(path)+'.data.bin').write_bytes(data)
        with self.source.open('rb') as f:f.seek(self.tensors['output.weight']['file_offset']);head=struct.unpack('<8320f',f.read(8320*4))
        z=[math.fsum(head[i*32+j]*h[j] for j in range(32)) for i in range(260)];Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f',*z));return path

    def setUp(self):
        fixtures.HalfFFNTests.setUp(self)
        # First setup uses our trace override, then declare nontrivial source/competitor heads.
        with self.source.open('r+b') as f:
            t=self.tensors['output.weight'];f.seek(t['file_offset']+4);f.write(struct.pack('<f',1.))
            f.seek(t['file_offset']+4*32*4);f.write(struct.pack('<3f',2.,0.,1.))
        self.edit=self.trace('contrast-edit',[1]+[0]*63);self.control=self.trace('contrast-control',[0,1]+[0]*62)
        self.cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]},{'trace_file':str(self.control),'role':'preserve'}]

    def plan(self,label='contrast',**kw):return plan_float_ffn(self.cases,self.root/(label+'.json'),self.allowed,columns=[0,1],**kw)

    def test_default_direction_field_is_omitted_and_explicit_target_is_identical(self):
        # Target-only cannot separate the deliberately larger competitor in this fixture.
        with self.assertRaisesRegex(ValueError,'cannot separate'):self.plan()
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+4*32*4);f.write(struct.pack('<3f',0.,0.,0.))
        self.edit=self.trace('normal-edit',[1]+[0]*63);self.control=self.trace('normal-control',[0,1]+[0]*62)
        # Update the synthetic logits for removed head4.
        for path in (self.edit,self.control):
            z=bytearray(Path(str(path)+'.logits.bin').read_bytes());struct.pack_into('<f',z,16,0.);Path(str(path)+'.logits.bin').write_bytes(z)
        self.cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]},{'trace_file':str(self.control),'role':'preserve'}]
        a=self.plan('default');b=self.plan('explicit',direction_mode='target')
        x=json.loads(Path(a['recording_file']).read_text());self.assertEqual(x,json.loads(Path(b['recording_file']).read_text()));self.assertNotIn('direction_mode',x['inputs'])

    def test_contrast_with_finite_upper_bound_exports_exact_actual_F32(self):
        p=self.plan(direction_mode='target_minus_source');a=json.loads(Path(p['recording_file']).read_text());factor=a['factors'][0]
        self.assertEqual(factor['source_token_id'],0);self.assertAlmostEqual(factor['direction'][0],1/math.sqrt(2));self.assertAlmostEqual(factor['direction'][1],-1/math.sqrt(2))
        self.assertIsNotNone(factor['response_interval']['upper_bound']);self.assertGreater(factor['response_interval']['negative_slope_constraints'],0)
        e=export_float_ffn(p['recording_file'],self.root/'contrast.gguf',self.allowed);self.assertEqual(e['sha256'],p['candidate_sha256']);self.assertTrue(e['receipt_recomputed'])

    def test_direction_or_source_pair_or_interval_tampering_refuses(self):
        r=self.plan(direction_mode='target_minus_source');path=Path(r['recording_file']);original=json.loads(path.read_text())
        for kind in ('mode','source','interval'):
            a=deepcopy(original)
            if kind=='mode':a['inputs']['direction_mode']='target'
            elif kind=='source':a['factors'][0]['source_token_id']=1
            else:a['factors'][0]['response_interval']['upper_bound']+=1
            path.write_text(json.dumps(a))
            with self.assertRaises(ValueError):export_float_ffn(path,self.root/('tampered-'+kind+'.gguf'),self.allowed)
            self.assertFalse((self.root/('tampered-'+kind+'.gguf')).exists())

    def test_invalid_direction_refuses_before_reading_recording(self):
        with mock.patch('gguf_debugger.float_ffn._recording',side_effect=AssertionError('must not read')):
            for mode in ('other',None,True,[],{}):
                with self.assertRaises(ValueError):self.plan(direction_mode=mode)

    def test_inconsistent_development_source_pair_and_infeasible_interval_refuse(self):
        extra=self.trace('other-source',[100]+[0]*63)
        cases=self.cases+[{'trace_file':str(extra),'role':'edit','target_token_ids':[2]}]
        with self.assertRaisesRegex(ValueError,'consistent source argmax'):
            plan_float_ffn(cases,self.root/'inconsistent.json',self.allowed,columns=[0,1],direction_mode='target_minus_source')
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+4*32*4+8);f.write(struct.pack('<f',0.))
        self.edit=self.trace('infeasible-edit',[1]+[0]*63);self.control=self.trace('infeasible-control',[0,1]+[0]*62)
        self.cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]},{'trace_file':str(self.control),'role':'preserve'}]
        with self.assertRaisesRegex(ValueError,'No positive interior'):self.plan(direction_mode='target_minus_source')
        self.assertFalse((self.root/'contrast.json').exists())

    def test_actual_MCP_contrast_plan_and_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();r=await s.call_tool('model_plan_float_ffn_response',{'cases':self.cases,'columns':[0,1],'direction_mode':'target_minus_source'});self.assertFalse(r.isError,r.content)
                    e=await s.call_tool('model_export_float_ffn_response',{'recording_file':r.structuredContent['recording_file']});self.assertFalse(e.isError,e.content);self.assertEqual(e.structuredContent['sha256'],r.structuredContent['candidate_sha256'])
        asyncio.run(run())
