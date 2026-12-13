"""Declared wider subspaces: algebra, byte ownership and real MCP exports."""
import asyncio
from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest import mock
import numpy as np
import test_half_ffn as fixtures
from fixture_gguf import _tiny_llama,make_gguf
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn
from gguf_debugger.metric_response import solve_metric_response
from gguf_debugger.mixed_ffn import preview_mixed_ffn
from gguf_debugger.reader import GGUF


class FloatWidthTests(unittest.TestCase):
    trace=fixtures.HalfFFNTests.trace
    allowed=fixtures.HalfFFNTests.allowed

    def setUp(self):
        fixtures.HalfFFNTests.setUp(self)
        tensors,metadata=_tiny_llama();converted=[]
        for t in tensors:
            if t.name in ('blk.0.ffn_up.weight','blk.0.ffn_gate.weight'):t=replace(t,shape=(32,512),payload=bytes(32*512*4))
            if t.name=='blk.0.ffn_down.weight':t=replace(t,shape=(512,32),kind=1,payload=struct.pack('<16384e',.25,*([0]*16383)))
            if t.name=='output.weight':
                values=[0.]*8320;values[64]=1.;t=replace(t,payload=struct.pack('<8320f',*values))
            converted.append(t)
        metadata=[(k,t,512 if k=='llama.feed_forward_length' else v) for k,t,v in metadata]
        make_gguf(converted,metadata).write(self.source)
        self.edit=self.trace('wide-edit',[1,0]+[1]*510);self.control=self.trace('wide-control',[0,1]+[0]*510)
        self.cal=self.trace('wide-cal',[1]+[0]*511)
        self.cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]},{'trace_file':str(self.control),'role':'preserve'}]

    def plan(self,name='wide',**kw):
        return plan_float_ffn(self.cases,self.root/(name+'.json'),self.allowed,calibration_trace_files=[str(self.cal)],**kw)

    def test_default_receipt_shape_and_explicit128_are_exactly_equal(self):
        a=self.plan('default',columns=[0,1]);b=self.plan('explicit',columns=[0,1],max_columns=128)
        x=json.loads(Path(a['recording_file']).read_text());y=json.loads(Path(b['recording_file']).read_text())
        self.assertEqual(x,y);self.assertNotIn('max_columns',x['inputs']);self.assertEqual(len(self.plan('auto')['columns']),128)

    def test512_column_metric_has_analytic_optimum_and_beats_embedded_incumbent(self):
        a=[[1.]+[0.]*511];c=[[1.]*512]
        with self.assertRaisesRegex(ValueError,'1..128'):solve_metric_response(a,[1.],c,100.)
        s,g=solve_metric_response(a,[1.],c,100.,max_width=512)
        self.assertAlmostEqual(s[0],1.)
        for v in s[1:]:self.assertAlmostEqual(v,-100/(512+511*100))
        gradient=np.asarray(s)+100*np.mean(s)*np.ones(512)
        self.assertLess(float(np.max(np.abs(gradient[1:]))),1e-10)
        incumbent=[1.]+[0.]*511
        self.assertLess(g['objective'],sum(v*v for v in incumbent)+100*sum(incumbent)**2/512)

    def test_wide_plan_export_recomputes_and_only_owned_cells_change(self):
        with self.assertRaisesRegex(ValueError,'1..128'):self.plan('refused',columns=list(range(512)))
        result=self.plan(max_columns=512);self.assertEqual(len(result['columns']),512)
        narrow=self.plan('narrow',columns=[0,1]);self.assertLess(result['delta_l2'],narrow['delta_l2'])
        exported=export_float_ffn(result['recording_file'],self.root/'wide.gguf',self.allowed)
        self.assertEqual(result['candidate_sha256'],exported['sha256']);self.assertTrue(exported['receipt_recomputed'])
        with GGUF(self.source) as old,GGUF(exported['file']) as new:
            for t in old.tensors(limit=100)['items']:
                if t['name']=='blk.0.ffn_down.weight':continue
                u=new.tensor(t['name'])
                with self.source.open('rb') as x,Path(exported['file']).open('rb') as y:
                    x.seek(t['file_offset']);y.seek(u['file_offset']);self.assertEqual(x.read(t['nbytes']),y.read(u['nbytes']))
            t=new.tensor('blk.0.ffn_down.weight')
        with Path(exported['file']).open('rb') as f:f.seek(t['file_offset']);w=struct.unpack('<16384f',f.read(t['nbytes']))
        self.assertEqual(w[1],0.);self.assertTrue(all(v==0. for v in w[512:]));self.assertTrue(all(w[j]!=0. for j in [0,2,511]))

    def test_receipt_capacity_and_factor_tampering_cannot_publish(self):
        r=self.plan(max_columns=512);path=Path(r['recording_file']);original=json.loads(path.read_text())
        for kind in ('capacity','factor'):
            a=deepcopy(original)
            if kind=='capacity':del a['inputs']['max_columns']
            else:a['factors'][0]['solution'][511]+=.01
            path.write_text(json.dumps(a))
            with self.assertRaises(ValueError):export_float_ffn(path,self.root/(kind+'.gguf'),self.allowed)
            self.assertFalse((self.root/(kind+'.gguf')).exists())

    def test_invalid_capacity_rejected_before_recording_payload(self):
        with mock.patch('gguf_debugger.float_ffn._recording',side_effect=AssertionError('must not read')):
            for capacity in (True,127,129,511,513,512.,'512'):
                with self.subTest(capacity=capacity),self.assertRaises(ValueError):self.plan(max_columns=capacity)
        for width in (129,513):
            with self.assertRaises(ValueError):solve_metric_response([[1.]*width],[1.],[[1.]*width],max_width=128 if width==129 else 512)

    def test_dense_writer_requires_explicit_opt_in_and_retains_norm_gate(self):
        with GGUF(self.source) as m:t=m.tensor('blk.0.ffn_down.weight')
        from gguf_debugger.last_ffn import sha
        patch={'schema':1,'method':'dense_last_ffn_f32_v1','source_sha256':sha(self.source),'tensor':t,'columns':list(range(512)),'factors':[{'direction':[1.]+[0.]*31,'solution':[.001]*512}]}
        with self.assertRaises(ValueError):preview_mixed_ffn(self.source,patch)
        patch['max_columns']=512;self.assertFalse(preview_mixed_ffn(self.source,patch)['new_model_file_written'])
        patch['method']='mixed_last_ffn_f32_v70'
        with self.assertRaises(ValueError):preview_mixed_ffn(self.source,patch)
        patch['method']='dense_last_ffn_f32_v1';patch['factors'][0]['solution']=[10.]*512
        with self.assertRaisesRegex(ValueError,'L2=100'):preview_mixed_ffn(self.source,patch)

    def test_actual_MCP_wide_plan_and_source_bound_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();r=await s.call_tool('model_plan_float_ffn_response',{'cases':self.cases,'max_columns':512,'calibration_trace_files':[str(self.cal)]});self.assertFalse(r.isError,r.content);a=r.structuredContent;self.assertEqual(len(a['columns']),512)
                    e=await s.call_tool('model_export_float_ffn_response',{'recording_file':a['recording_file']});self.assertFalse(e.isError,e.content);self.assertEqual(e.structuredContent['sha256'],a['candidate_sha256'])
        asyncio.run(run())
