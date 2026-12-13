import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn
from gguf_debugger.ffn_identifiability import explain_ffn_identifiability


class Float21CapacityTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    allowed=fixtures.HalfFFNTests.allowed
    trace=fixtures.HalfFFNTests.trace

    def test_explicit21_exports_and_diagnoses_while_legacy20_still_refuses(self):
        cases=self.cases*10+[self.cases[1]]
        for cap in (16,18,20):
            with self.subTest(cap=cap),self.assertRaisesRegex(ValueError,f'1..{cap}'):plan_float_ffn(cases,self.root/f'bad{cap}.json',self.allowed,columns=[0,1],max_trace_count=cap)
        p=plan_float_ffn(cases,self.root/'twentyone.json',self.allowed,columns=[0,1],max_trace_count=21);self.assertEqual(p['hard_points'],21);self.assertEqual(p['inputs']['max_trace_count'],21)
        exported=export_float_ffn(p['recording_file'],self.root/'model21.gguf',self.allowed);self.assertEqual(exported['sha256'],p['candidate_sha256'])
        r=explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(self.control));self.assertTrue(r['geometry']['query']['retained_system_identifies_query'])
        with mock.patch('gguf_debugger.float_ffn._recording',side_effect=AssertionError('must not read')):
            with self.assertRaisesRegex(ValueError,'1..21'):plan_float_ffn(cases+[cases[0]],self.root/'over21.json',self.allowed,max_trace_count=21)

    def test21_retains96_hard16M_source_caps_and_invalid_diagnostic_limits_refuse(self):
        for vocab,count,cal,reads,message in ((262144,3,['x']*16,2,'16M'),(260,7,[],6,'exceed96')):
            rec={'model':self.source,'path':self.edit,'frames':[{}]*16};trajectory=([{'logits':[0.],'target':2} for _ in range(16)],{}, {},'same');cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]*16}]*count
            with mock.patch('gguf_debugger.float_ffn._recording',return_value=rec),mock.patch('gguf_debugger.float_ffn._layout',return_value=({'hidden':64,'vocab':vocab},None)),mock.patch('gguf_debugger.float_ffn._trajectory',return_value=trajectory) as reader:
                with self.assertRaisesRegex(ValueError,message):plan_float_ffn(cases,self.root/'cap21.json',self.allowed,max_trace_count=21,calibration_trace_files=cal)
                self.assertEqual(reader.call_count,reads)
        p=plan_float_ffn(self.cases,self.root/'p.json',self.allowed,columns=[0,1],max_trace_count=21)
        for cap in (22,True,21.,'21'):
            obj=json.loads(Path(p['recording_file']).read_text());obj['inputs']['max_trace_count']=cap;bad=self.root/'bad.json';bad.write_text(json.dumps(obj))
            with mock.patch('gguf_debugger.ffn_identifiability._recording',side_effect=AssertionError('must not read')),self.assertRaisesRegex(ValueError,'bounded existing'):explain_ffn_identifiability(bad,self.allowed)

    def test_actual_MCP_two_contrast_factors21_export_and_explicit_diagnostic_target(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+(3*32+1)*4);f.write(struct.pack('<f',1.))
        first=self.trace('first',[1]+[0]*63);second=self.trace('second',[0,0,1]+[0]*61);control=self.trace('safe',[0,1]+[0]*62)
        cases=[{'trace_file':str(first),'role':'edit','target_token_ids':[2]},{'trace_file':str(second),'role':'edit','target_token_ids':[3]}]+[{'trace_file':str(control),'role':'preserve'}]*19
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();answer=await s.call_tool('model_plan_float_ffn_response',{'cases':cases,'columns':[0,1,2],'max_trace_count':21,'direction_mode':'target_minus_source'});self.assertFalse(answer.isError,answer.content);p=answer.structuredContent;receipt=json.loads(Path(p['recording_file']).read_text());self.assertEqual(p['factor_count'],2)
                    factors={f['target']:f for f in receipt['factors']};self.assertEqual(factors[2]['solution'][2],0.);self.assertEqual(factors[3]['solution'][0],0.)
                    exported=await s.call_tool('model_export_float_ffn_response',{'recording_file':p['recording_file']});self.assertFalse(exported.isError,exported.content);self.assertEqual(exported.structuredContent['sha256'],p['candidate_sha256'])
                    ambiguous=await s.call_tool('model_explain_ffn_response_identifiability',{'recording_file':p['recording_file']});self.assertTrue(ambiguous.isError)
                    explained=await s.call_tool('model_explain_ffn_response_identifiability',{'recording_file':p['recording_file'],'target_token_id':3,'query_trace_file':str(control)});self.assertFalse(explained.isError,explained.content);self.assertTrue(explained.structuredContent['geometry']['query']['retained_system_identifies_query']);self.assertEqual(explained.structuredContent['other_factors_held_fixed'],1)
        asyncio.run(run())
