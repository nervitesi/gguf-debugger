import asyncio
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn
from gguf_debugger.ffn_identifiability import explain_ffn_identifiability


class IdentifiabilityCapacityTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    allowed=fixtures.HalfFFNTests.allowed
    trace=fixtures.HalfFFNTests.trace

    def plan20(self):return plan_float_ffn(self.cases*10,self.root/'twenty.json',self.allowed,columns=[0,1,2],max_trace_count=20)

    def test20_receipt_recomputes_and_cached_query_remains_identified_with_invalid_caps_refused(self):
        planned=self.plan20();before=list(self.root.glob('*.gguf'))
        for i in range(2):
            r=explain_ffn_identifiability(planned['recording_file'],self.allowed,query_trace_file=str(self.control),output=self.root/f'report{i}.json')
            self.assertEqual(r['verification_cache']['hit'],bool(i));self.assertEqual(r['geometry']['numerical_rank'],2);self.assertTrue(r['geometry']['query']['retained_system_identifies_query']);self.assertLess(max(abs(v) for v in r['geometry']['query']['interval']),1e-6)
        self.assertEqual(before,list(self.root.glob('*.gguf')))
        for cap in (22,True,20.,'20'):
            changed=json.loads(Path(planned['recording_file']).read_text());changed['inputs']['max_trace_count']=cap;bad=self.root/'bad.json';bad.write_text(json.dumps(changed))
            with self.subTest(cap=cap),mock.patch('gguf_debugger.ffn_identifiability._recording',side_effect=AssertionError('must not read')),self.assertRaisesRegex(ValueError,'bounded existing'):explain_ffn_identifiability(bad,self.allowed)

    def test_actual_MCP_identifiability_accepts_the_new20_trace_receipt_without_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        planned=self.plan20()
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();answer=await s.call_tool('model_explain_ffn_response_identifiability',{'recording_file':planned['recording_file'],'query_trace_file':str(self.control)})
                    self.assertFalse(answer.isError,answer.content);r=answer.structuredContent;self.assertTrue(r['geometry']['query']['retained_system_identifies_query']);self.assertFalse(r['new_weight_plan']);self.assertEqual(r,json.loads(Path(r['identifiability_report_file']).read_text()))
        asyncio.run(run());self.assertFalse(list((self.root/'work').glob('*.gguf')))
