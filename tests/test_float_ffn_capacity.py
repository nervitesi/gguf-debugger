import asyncio
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn


class FloatTraceCapacityTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    trace=fixtures.HalfFFNTests.trace
    allowed=fixtures.HalfFFNTests.allowed

    def test_default_receipt_and_explicit16_remain_identical(self):
        a=plan_float_ffn(self.cases,self.root/'old.json',self.allowed,columns=[0,1]);b=plan_float_ffn(self.cases,self.root/'same.json',self.allowed,columns=[0,1],max_trace_count=16)
        before=json.loads(Path(a['recording_file']).read_text());after=json.loads(Path(b['recording_file']).read_text());self.assertEqual(before,after);self.assertNotIn('max_trace_count',before['inputs']);result=export_float_ffn(a['recording_file'],self.root/'old-export.gguf',self.allowed);self.assertEqual(result['sha256'],a['candidate_sha256'])

    def test18_is_opt_in_and_source_bound_receipt_recomputes(self):
        cases=self.cases*9
        with self.assertRaisesRegex(ValueError,'1..16'):plan_float_ffn(cases,self.root/'default.json',self.allowed,columns=[0,1])
        r=plan_float_ffn(cases,self.root/'expanded.json',self.allowed,columns=[0,1],max_trace_count=18);self.assertEqual(r['hard_points'],18);self.assertEqual(r['inputs']['max_trace_count'],18);e=export_float_ffn(r['recording_file'],self.root/'expanded.gguf',self.allowed);self.assertEqual(e['sha256'],r['candidate_sha256'])

    def test_other_capacity_values_and19_cases_refused_before_reading(self):
        with mock.patch('gguf_debugger.float_ffn._recording',side_effect=AssertionError('must not read')):
            for value in (True,15,17,19,22,18.,20.,'18','20'):
                with self.subTest(value=value),self.assertRaises(ValueError):plan_float_ffn(self.cases,self.root/'bad.json',self.allowed,max_trace_count=value)
            with self.assertRaisesRegex(ValueError,'1..18'):plan_float_ffn(self.cases*9+[self.cases[0]],self.root/'too-many.json',self.allowed,max_trace_count=18)

    def test20_is_explicit_and_export_recomputes_without_changing18(self):
        cases=self.cases*10
        with self.assertRaisesRegex(ValueError,'1..18'):plan_float_ffn(cases,self.root/'legacy18.json',self.allowed,columns=[0,1],max_trace_count=18)
        r=plan_float_ffn(cases,self.root/'twenty.json',self.allowed,columns=[0,1],max_trace_count=20)
        self.assertEqual(r['hard_points'],20);self.assertEqual(r['inputs']['max_trace_count'],20)
        e=export_float_ffn(r['recording_file'],self.root/'twenty.gguf',self.allowed);self.assertEqual(e['sha256'],r['candidate_sha256'])
        with mock.patch('gguf_debugger.float_ffn._recording',side_effect=AssertionError('must not read')):
            with self.assertRaisesRegex(ValueError,'1..20'):plan_float_ffn(cases+[cases[0]],self.root/'over20.json',self.allowed,max_trace_count=20)

    def test20_retains96_point_and16M_global_caps(self):
        for vocab,count,calibration,reads,message in ((262144,3,['x']*16,2,'16M'),(260,7,[],6,'exceed96')):
            rec={'model':self.source,'path':self.edit,'frames':[{}]*16};trajectory=([{'logits':[0.],'target':2} for _ in range(16)],{}, {},'same');cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]*16} for _ in range(count)]
            with mock.patch('gguf_debugger.float_ffn._recording',return_value=rec),mock.patch('gguf_debugger.float_ffn._layout',return_value=({'hidden':64,'vocab':vocab},None)),mock.patch('gguf_debugger.float_ffn._trajectory',return_value=trajectory) as reader:
                with self.assertRaisesRegex(ValueError,message):plan_float_ffn(cases,self.root/'cap20.json',self.allowed,max_trace_count=20,calibration_trace_files=calibration)
                self.assertEqual(reader.call_count,reads)

    def test_opt_in_does_not_raise_global_point_or_logit_budgets(self):
        for vocab,count,calibration,reads,message in ((262144,3,['x']*16,2,'16M'),(260,7,[],6,'exceed96')):
            rec={'model':self.source,'path':self.edit,'frames':[{}]*16};trajectory=([{'logits':[0.],'target':2} for _ in range(16)],{}, {},'same');cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]*16} for _ in range(count)]
            with mock.patch('gguf_debugger.float_ffn._recording',return_value=rec),mock.patch('gguf_debugger.float_ffn._layout',return_value=({'hidden':64,'vocab':vocab},None)),mock.patch('gguf_debugger.float_ffn._trajectory',return_value=trajectory) as reader:
                with self.assertRaisesRegex(ValueError,message):plan_float_ffn(cases,self.root/'cap.json',self.allowed,max_trace_count=18,calibration_trace_files=calibration)
                self.assertEqual(reader.call_count,reads)

    def test_actual_MCP18_case_plan_and_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            p=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(p) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();r=await s.call_tool('model_plan_float_ffn_response',{'cases':self.cases*9,'columns':[0,1],'max_trace_count':18});self.assertFalse(r.isError,r.content);self.assertEqual(r.structuredContent['hard_points'],18)
                    e=await s.call_tool('model_export_float_ffn_response',{'recording_file':r.structuredContent['recording_file']});self.assertFalse(e.isError,e.content);self.assertEqual(e.structuredContent['sha256'],r.structuredContent['candidate_sha256'])
                    twenty=await s.call_tool('model_plan_float_ffn_response',{'cases':self.cases*10,'columns':[0,1],'max_trace_count':20});self.assertFalse(twenty.isError,twenty.content);self.assertEqual(twenty.structuredContent['hard_points'],20)
                    exported=await s.call_tool('model_export_float_ffn_response',{'recording_file':twenty.structuredContent['recording_file']});self.assertFalse(exported.isError,exported.content);self.assertEqual(exported.structuredContent['sha256'],twenty.structuredContent['candidate_sha256'])
        asyncio.run(run())
