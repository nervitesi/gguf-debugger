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
from gguf_debugger.float_ffn import plan_float_ffn
import gguf_debugger.ffn_identifiability as module

class FactorContributionTests(unittest.TestCase):
    allowed=fixtures.HalfFFNTests.allowed
    trace=fixtures.HalfFFNTests.trace

    def setUp(self):
        fixtures.HalfFFNTests.setUp(self);module._clear_verified_proofs();self.addCleanup(module._clear_verified_proofs)
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+(3*32+1)*4);f.write(struct.pack('<f',1.))
        first=self.trace('first',[1]+[0]*63);second=self.trace('second',[0,0,1]+[0]*61);control=self.trace('safe',[0,1]+[0]*62);self.query=self.trace('query',[.5,0,.75]+[0]*61)
        self.plan=plan_float_ffn([{'trace_file':str(first),'role':'edit','target_token_ids':[2]},{'trace_file':str(second),'role':'edit','target_token_ids':[3]},{'trace_file':str(control),'role':'preserve'}],self.root/'receipt.json',self.allowed,columns=[0,1,2],direction_mode='target_minus_source')
        self.args={'query_trace_file':str(self.query),'target_token_id':2,'token_a':2,'token_b':3,'top_k':1}

    def test_optin_decomposes_both_signed_factors_conserves_gap_and_does_not_change_default_or_cache(self):
        before={p.name:p.read_bytes() for p in self.root.glob('*.gguf')}
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            default=module.explain_ffn_identifiability(self.plan['recording_file'],self.allowed,**self.args)
            explicit_false=module.explain_ffn_identifiability(self.plan['recording_file'],self.allowed,**self.args,include_factor_contributions=False)
            extra=module.explain_ffn_identifiability(self.plan['recording_file'],self.allowed,**self.args,include_factor_contributions=True)
            repeat=module.explain_ffn_identifiability(self.plan['recording_file'],self.allowed,**self.args)
            self.assertEqual(derive.call_count,1);self.assertTrue(extra['verification_cache']['hit']);self.assertFalse(extra['verification_cache']['query_results_cached'])
        pair=extra['geometry']['query']['token_pair'];parts=pair['factor_contributions'];entries=parts['factors'];self.assertEqual([v['target_token_id'] for v in entries],[2,3]);self.assertEqual([v['selected'] for v in entries],[True,False]);self.assertEqual([v['source_token_id'] for v in entries],[0,0]);self.assertLess(entries[0]['unrounded_pre_RMS_gap_contribution'],0);self.assertGreater(entries[1]['unrounded_pre_RMS_gap_contribution'],0)
        self.assertAlmostEqual(parts['source_pre_RMS_gap']+math.fsum(v['unrounded_pre_RMS_gap_contribution'] for v in entries),pair['unrounded_pre_RMS_gap_at_recorded_response']);self.assertLess(parts['sum_reconstruction_error'],1e-12);self.assertFalse(parts['stored_F32_rounding_included']);self.assertFalse(parts['individual_factor_intervention_verified'])
        stripped=deepcopy(extra['geometry']);del stripped['query']['token_pair']['factor_contributions'];self.assertEqual(stripped,default['geometry']);self.assertEqual(default['geometry'],explicit_false['geometry']);self.assertEqual(default['geometry'],repeat['geometry']);self.assertNotIn('factor_contributions',default['geometry']['query']['token_pair']);self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.glob('*.gguf')})
        # A returned report cannot poison later fresh factor responses.
        parts['factors'][0]['response']=12345.;again=module.explain_ffn_identifiability(self.plan['recording_file'],self.allowed,**self.args,include_factor_contributions=True);self.assertNotEqual(again['geometry']['query']['token_pair']['factor_contributions']['factors'][0]['response'],12345.)

    def test_legacy_target_direction_with_no_source_token_metadata_is_supported(self):
        edit=self.trace('legacy-edit',[1]+[0]*63);control=self.trace('legacy-control',[0,1]+[0]*62)
        plan=plan_float_ffn([{'trace_file':str(edit),'role':'edit','target_token_ids':[2]},{'trace_file':str(control),'role':'preserve'}],self.root/'legacy.json',self.allowed,columns=[0,1,2])
        r=module.explain_ffn_identifiability(plan['recording_file'],self.allowed,**self.args,include_factor_contributions=True)
        entry=r['geometry']['query']['token_pair']['factor_contributions']['factors'][0]
        expected=json.loads(Path(plan['recording_file']).read_text())['factors'][0]['boost']
        self.assertIsNone(entry['source_token_id']);self.assertTrue(entry['selected']);self.assertEqual(entry['fitted_response_boost'].hex(),expected.hex());self.assertNotEqual(entry['response'],entry['fitted_response_boost'])

    def test_invalid_flag_or_missing_query_pair_refuses_before_any_source_read(self):
        invalid=[{'include_factor_contributions':1},{'include_factor_contributions':'true'},{'include_factor_contributions':True},{'include_factor_contributions':True,'query_trace_file':'missing'},{'include_factor_contributions':True,'query_trace_file':'missing','token_a':2}]
        with mock.patch.object(module,'_recording',side_effect=AssertionError('must not read')):
            for args in invalid:
                with self.subTest(args=args),self.assertRaises(ValueError):module.explain_ffn_identifiability('missing',self.allowed,**args)
        module.explain_ffn_identifiability(self.plan['recording_file'],self.allowed,**self.args,include_factor_contributions=True)
        sidecar=Path(str(self.query)+'.logits.bin');data=bytearray(sidecar.read_bytes());struct.pack_into('<f',data,259*4,.125);sidecar.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'reconstruction'):module.explain_ffn_identifiability(self.plan['recording_file'],self.allowed,**self.args,include_factor_contributions=True)

    def test_actual_MCP_accepts_optin_and_returns_all_factor_components_on_verified_query(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();args={'recording_file':self.plan['recording_file'],**self.args};default=await s.call_tool('model_explain_ffn_response_identifiability',args);self.assertFalse(default.isError,default.content)
                    extra=await s.call_tool('model_explain_ffn_response_identifiability',{**args,'include_factor_contributions':True});self.assertFalse(extra.isError,extra.content);report=extra.structuredContent;parts=report['geometry']['query']['token_pair']['factor_contributions'];self.assertEqual(len(parts['factors']),2);self.assertTrue(report['verification_cache']['hit']);self.assertFalse(report['new_weight_plan']);self.assertFalse(report['model_files_modified']);self.assertFalse(report['new_native_execution'])
                    stripped=deepcopy(report['geometry']);del stripped['query']['token_pair']['factor_contributions'];self.assertEqual(stripped,default.structuredContent['geometry'])
        asyncio.run(run())
