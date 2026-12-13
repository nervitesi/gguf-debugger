import asyncio
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import test_ffn_factor_contributions as fixtures
from gguf_debugger.float_ffn import plan_float_ffn
import gguf_debugger.ffn_identifiability as ident
import gguf_debugger.ffn_response_compare as comparison


class ResponseCompareTests(unittest.TestCase):
    allowed=fixtures.FactorContributionTests.allowed
    trace=fixtures.FactorContributionTests.trace

    def setUp(self):
        fixtures.FactorContributionTests.setUp(self)
        inputs=json.loads(Path(self.plan['recording_file']).read_text())['inputs']
        self.cases=inputs['cases'];self.query=self.trace('comparison-query',[.5,0,.75,.8]+[0]*60)
        self.before=plan_float_ffn(self.cases,self.root/'before.json',self.allowed,columns=[0,1,2,3],direction_mode='target_minus_source')
        guard=self.trace('guard',[1,0,1,1]+[0]*60)
        self.after=plan_float_ffn(self.cases+[{'trace_file':str(guard),'role':'preserve'}],self.root/'after.json',self.allowed,columns=[0,1,2,3],direction_mode='target_minus_source')
        self.args={'before_recording_file':self.before['recording_file'],'after_recording_file':self.after['recording_file'],
            'query_trace_file':str(self.query),'frame_index':0,'target_token_id':2,'token_a':2,'token_b':3}

    def call(self,**extra):return comparison.compare_ffn_responses(**{**self.args,**extra},allowed=self.allowed)

    def test_kept_boost_and_direction_can_have_changed_response_signed_conservation_cache_and_default_identity(self):
        models={p.name:p.read_bytes() for p in self.root.glob('*.gguf')}
        with mock.patch.object(ident,'_derive',wraps=ident._derive) as derive:
            r=self.call();again=self.call();self.assertEqual(derive.call_count,2)
            self.assertFalse(r['before']['verification_cache']['hit']);self.assertFalse(r['after']['verification_cache']['hit'])
            self.assertTrue(again['before']['verification_cache']['hit']);self.assertTrue(again['after']['verification_cache']['hit'])
        self.assertFalse(r['query_results_cached']);self.assertTrue(r['both_receipts_exactly_verified'])
        self.assertTrue(all(f['fitted_boost_unchanged'] and f['direction_unchanged'] for f in r['factors']))
        self.assertTrue(all(abs(f['response_change'])>0.01 for f in r['factors']))
        self.assertAlmostEqual(math.fsum(f['unrounded_gap_contribution_change'] for f in r['factors']),r['unrounded_gap_change'])
        self.assertLess(r['sum_reconstruction_error'],1e-10);self.assertFalse(r['stored_F32_rounding_included'])
        oldargs={k:v for k,v in self.args.items() if k not in ('before_recording_file','after_recording_file')}
        baseline=ident.explain_ffn_identifiability(self.before['recording_file'],self.allowed,**oldargs)
        r['factors'][0]['before']['response']=99999.
        fresh=self.call();self.assertNotEqual(fresh['factors'][0]['before']['response'],99999.)
        repeat=ident.explain_ffn_identifiability(self.before['recording_file'],self.allowed,**oldargs)
        self.assertEqual(baseline['geometry'],repeat['geometry']);self.assertNotIn('factor_contributions',repeat['geometry']['query']['token_pair'])
        same=self.call(after_recording_file=self.before['recording_file']);self.assertEqual(same['unrounded_gap_change'],0.)
        self.assertEqual(models,{p.name:p.read_bytes() for p in self.root.glob('*.gguf')})

    def test_added_removed_legacy_factor_and_coordinate_changes_are_explicit(self):
        legacy=plan_float_ffn([self.cases[0],self.cases[2]],self.root/'legacy-comparison.json',self.allowed,columns=[0,1,2,3,4])
        added=self.call(before_recording_file=legacy['recording_file']);rows={f['target_token_id']:f for f in added['factors']}
        self.assertFalse(added['columns_unchanged']);self.assertIsNone(rows[2]['before']['source_token_id']);self.assertEqual(rows[3]['presence'],'added');self.assertIsNone(rows[3]['before']);self.assertIsNone(rows[3]['response_change'])
        removed=self.call(after_recording_file=legacy['recording_file']);self.assertEqual(removed['factors'][1]['presence'],'removed');self.assertIsNone(removed['factors'][1]['after'])

    def test_first_receipt_changed_during_second_proof_refuses_publication(self):
        real=comparison._explain_ffn_identifiability;count=0;output=self.root/'no-race-report.json'
        def race(*args,**kwargs):
            nonlocal count
            result=real(*args,**kwargs);count+=1
            if count==2:
                path=Path(self.before['recording_file']);path.write_text(path.read_text()+' ')
            return result
        with mock.patch.object(comparison,'_explain_ffn_identifiability',side_effect=race):
            with self.assertRaisesRegex(ValueError,'changed'):self.call(output=output)
        self.assertFalse(output.exists());self.assertFalse(list(self.root.glob('.no-race-report*')))

    def test_original_receipt_alias_retargeted_after_second_proof_is_rejected(self):
        alias=self.root/'receipt-alias.json';alias.symlink_to(self.before['recording_file'])
        real=comparison._explain_ffn_identifiability;count=0;output=self.root/'no-alias-report.json'
        def race(*args,**kwargs):
            nonlocal count
            result=real(*args,**kwargs);count+=1
            if count==2:alias.unlink();alias.symlink_to(self.after['recording_file'])
            return result
        with mock.patch.object(comparison,'_explain_ffn_identifiability',side_effect=race):
            with self.assertRaisesRegex(ValueError,'resolution changed'):self.call(before_recording_file=alias,output=output)
        self.assertFalse(output.exists())

    def test_atomic_publication_rechecks_both_receipts_and_removes_staged_output_on_race(self):
        output=self.root/'atomic-comparison.json';real=comparison._publish
        def race(path,result,verify):
            receipt=Path(self.before['recording_file']);receipt.write_text(receipt.read_text()+' ')
            return real(path,result,verify)
        with mock.patch.object(comparison,'_publish',side_effect=race):
            with self.assertRaisesRegex(ValueError,'changed'):self.call(output=output)
        self.assertFalse(output.exists());self.assertFalse(list(self.root.glob('.atomic-comparison*')))

    def test_invalid_options_before_IO_and_stale_query_after_warm_proof_and_foreign_source_refused(self):
        with mock.patch.object(comparison,'_explain_ffn_identifiability',side_effect=AssertionError('must not read')):
            for changes in ({'frame_index':True},{'token_a':True},{'token_b':2},{'reuse_verified_receipt':1},{'query_trace_file':None}):
                with self.subTest(changes=changes),self.assertRaises(ValueError):self.call(**changes)
        real=comparison._explain_ffn_identifiability;count=0
        def foreign(*args,**kwargs):
            nonlocal count
            report,guard,context=real(*args,**kwargs);count+=1
            if count==2:report['source_sha256']='0'*64
            return report,guard,context
        with mock.patch.object(comparison,'_explain_ffn_identifiability',side_effect=foreign):
            with self.assertRaisesRegex(ValueError,'same source'):self.call()
        self.call();sidecar=Path(str(self.query)+'.logits.bin');raw=bytearray(sidecar.read_bytes());raw[-4:]=b'\x00\x00\x80?';sidecar.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'reconstruction'):self.call()

    def test_actual_MCP_comparison_no_effects_default_report_unchanged_and_root_refusal(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize()
                    args={k:v for k,v in self.args.items() if k not in ('before_recording_file','after_recording_file')}
                    baseline=await s.call_tool('model_explain_ffn_response_identifiability',{'recording_file':self.before['recording_file'],**args});self.assertFalse(baseline.isError,baseline.content)
                    r=await s.call_tool('model_compare_ffn_responses',self.args);self.assertFalse(r.isError,r.content);v=r.structuredContent
                    self.assertTrue(v['both_receipts_exactly_verified']);self.assertFalse(v['new_native_execution']);self.assertFalse(v['model_files_modified']);self.assertFalse(v['new_weight_plan']);self.assertTrue(Path(v['comparison_report_file']).is_file())
                    self.assertEqual(json.loads(Path(v['comparison_report_file']).read_text()),v)
                    repeat=await s.call_tool('model_explain_ffn_response_identifiability',{'recording_file':self.before['recording_file'],**args});self.assertFalse(repeat.isError,repeat.content);self.assertEqual(baseline.structuredContent['geometry'],repeat.structuredContent['geometry'])
                    refused=await s.call_tool('model_compare_ffn_responses',{**self.args,'query_trace_file':'/etc/hosts'});self.assertTrue(refused.isError)
        asyncio.run(run())
