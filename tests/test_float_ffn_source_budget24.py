import asyncio
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn
from gguf_debugger.ffn_identifiability import explain_ffn_identifiability

class SourceBudget24Tests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    allowed=fixtures.HalfFFNTests.allowed
    trace=fixtures.HalfFFNTests.trace

    def test_old_source_caps_still_refuse_and24M_admits_full_budget_before_payload(self):
        # 128hard+16cal @151936vocab=21,878,784 scalars:24M is required.
        rec={'model':self.source,'path':self.edit,'frames':[{}]*16};single={**rec,'frames':[{}]};cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]*16}]+[{'trace_file':str(self.control),'role':'preserve','target_token_ids':[0]*16}]*7
        def trajectory(case,*args):
            count=1 if case['trace_file']=='cal' else 16
            return ([{'logits':[0.],'target':2,'x':[0.]*64} for _ in range(count)],{}, {},'same')
        for cap,reads in ((16_000_000,5),(20_000_000,7),(24_000_000,24)):
            with mock.patch('gguf_debugger.float_ffn._recording',side_effect=lambda f,*args:single if f=='cal' else rec),mock.patch('gguf_debugger.float_ffn._layout',return_value=({'hidden':64,'vocab':151936,'down':{}},None)),mock.patch('gguf_debugger.float_ffn._trajectory',side_effect=trajectory) as reader,mock.patch('gguf_debugger.float_ffn._batches',side_effect=RuntimeError('payload reached')):
                expected=RuntimeError if cap==24_000_000 else ValueError;message='payload reached' if cap==24_000_000 else str(cap//1_000_000)+'M'
                with self.assertRaisesRegex(expected,message):plan_float_ffn(cases,self.root/'budget.json',self.allowed,columns=[0,1],max_trace_count=24,max_hard_points=128,max_source_logits=cap,calibration_trace_files=['cal']*16)
                self.assertEqual(reader.call_count,reads)
        for cap in (24_000_001,24e6,True,'24000000'):
            with mock.patch('gguf_debugger.float_ffn._recording',side_effect=AssertionError('must not read')),self.assertRaisesRegex(ValueError,'max_source_logits'):plan_float_ffn(self.cases,self.root/'invalid.json',self.allowed,max_source_logits=cap)

    def test24M_export_diagnostic_cache_and_default_receipts_remain_exact(self):
        import gguf_debugger.ffn_identifiability as mod
        mod._clear_verified_proofs();self.addCleanup(mod._clear_verified_proofs)
        default=plan_float_ffn(self.cases,None,self.allowed,_full=True,columns=[0,1]);explicit=plan_float_ffn(self.cases,None,self.allowed,_full=True,columns=[0,1],max_source_logits=16_000_000);self.assertEqual(default,explicit);self.assertNotIn('max_source_logits',default['inputs'])
        plan=plan_float_ffn(self.cases,self.root/'24.json',self.allowed,columns=[0,1],max_source_logits=24_000_000);self.assertEqual(plan['inputs']['max_source_logits'],24_000_000);self.assertEqual(plan['candidate_sha256'],default['candidate_sha256'])
        e=export_float_ffn(plan['recording_file'],self.root/'new.gguf',self.allowed);self.assertEqual(e['sha256'],plan['candidate_sha256'])
        a=explain_ffn_identifiability(plan['recording_file'],self.allowed,query_trace_file=str(self.control));b=explain_ffn_identifiability(plan['recording_file'],self.allowed,query_trace_file=str(self.control));self.assertEqual(a['geometry'],b['geometry']);self.assertTrue(b['verification_cache']['hit'])
        raw=json.loads(Path(plan['recording_file']).read_text());raw['inputs']['max_source_logits']=24_000_001;bad=self.root/'bad.json';bad.write_text(json.dumps(raw))
        with mock.patch.object(mod,'_recording',side_effect=AssertionError('must not read')),self.assertRaisesRegex(ValueError,'bounded existing'):explain_ffn_identifiability(bad,self.allowed)

    def test_actual_MCP24M_roundtrip_export_and_diagnostic(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();answer=await session.call_tool('model_plan_float_ffn_response',{'cases':self.cases,'columns':[0,1],'max_source_logits':24_000_000});self.assertFalse(answer.isError,answer.content);p=answer.structuredContent;self.assertEqual(p['inputs']['max_source_logits'],24_000_000)
                    exported=await session.call_tool('model_export_float_ffn_response',{'recording_file':p['recording_file']});self.assertFalse(exported.isError,exported.content);self.assertEqual(exported.structuredContent['sha256'],p['candidate_sha256'])
                    report=await session.call_tool('model_explain_ffn_response_identifiability',{'recording_file':p['recording_file'],'query_trace_file':str(self.control)});self.assertFalse(report.isError,report.content);self.assertTrue(report.structuredContent['geometry']['query']['retained_system_identifies_query'])
        asyncio.run(run())
