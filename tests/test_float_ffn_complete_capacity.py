import asyncio
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn
import gguf_debugger.ffn_identifiability as diagnostic

class CompleteCapacityTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    allowed=fixtures.HalfFFNTests.allowed
    trace=fixtures.HalfFFNTests.trace

    def controls(self,label,count):
        path=self.root/(label+'.jsonl');original=[json.loads(v) for v in self.control.read_text().splitlines()];payload=Path(str(self.control)+'.data.bin').read_bytes();logits=Path(str(self.control)+'.logits.bin').read_bytes();run=deepcopy(original[0]);run.update(run_id=label,replay_token_ids=[0]*(count-1),logits_file=path.name+'.logits.bin');events=[run]
        for i in range(count):
            for event in original[1:-1]:
                e=deepcopy(event);e['phase']='prefill' if i==0 else 'decode'
                if e['event']=='tensor':e.update(run_id=label,token_position_start=i,token_position_end_exclusive=i+1,data_file=path.name+'.data.bin',data_offset_bytes=e['data_offset_bytes']+i*len(payload))
                else:e.update(input_position=i,input_token_id=4 if i==0 else 0,offset_bytes=i*len(logits))
                events.append(e)
        events.append({'event':'summary','status':'completed'});path.write_text(''.join(json.dumps(e)+'\n' for e in events));Path(str(path)+'.data.bin').write_bytes(payload*count);Path(str(path)+'.logits.bin').write_bytes(logits*count);return path

    def complete_cases(self):
        five=self.controls('five',5);two=self.controls('two',2)
        return [self.cases[0]]+[{'trace_file':str(five),'role':'preserve','target_token_ids':[0]*5}]*21+[{'trace_file':str(two),'role':'preserve','target_token_ids':[0,0]}]

    def test_complete108_points_require_optin_and_export_diagnose_cache_with_soft_calibration(self):
        diagnostic._clear_verified_proofs();self.addCleanup(diagnostic._clear_verified_proofs);cases=self.complete_cases();cal=self.trace('calibration',[1,0,1]+[0]*61)
        with self.assertRaisesRegex(ValueError,'1..16'):plan_float_ffn(cases,self.root/'default.json',self.allowed)
        with self.assertRaisesRegex(ValueError,'exceed96'):plan_float_ffn(cases,self.root/'hard96.json',self.allowed,max_trace_count=24)
        kwargs={'columns':[0,1,2],'max_trace_count':24,'max_hard_points':128,'max_source_logits':20_000_000,'calibration_trace_files':[str(cal)]}
        p=plan_float_ffn(cases,self.root/'full.json',self.allowed,**kwargs);self.assertEqual(p['hard_points'],108);self.assertEqual(p['preserve_points'],107);self.assertEqual(p['calibration_points'],1)
        e=export_float_ffn(p['recording_file'],self.root/'full.gguf',self.allowed);self.assertEqual(e['sha256'],p['candidate_sha256'])
        with mock.patch.object(diagnostic,'_derive',wraps=diagnostic._derive) as derive:
            cold=diagnostic.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(self.control));warm=diagnostic.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(self.control));forced=diagnostic.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(self.control),reuse_verified_receipt=False)
            self.assertEqual(derive.call_count,2);self.assertTrue(warm['verification_cache']['hit']);self.assertEqual(warm['geometry'],forced['geometry']);self.assertEqual(cold['geometry']['constraint_rows'],108)
            raw=Path(str(cal)+'.data.bin');data=bytearray(raw.read_bytes());data[-1]^=1;raw.write_bytes(data)
            with self.assertRaisesRegex(ValueError,'changed'):diagnostic.explain_ffn_identifiability(p['recording_file'],self.allowed)
            self.assertEqual(derive.call_count,2)

    def test_source_logit_and_hard_caps_remain_independent_and_checked_before_payload(self):
        # At high vocab, even128hard is not permission to exceed16M;20M is not permission to exceed128hard.
        settings=[(200000,6,16,128,16_000_000,4,'16M'),(200000,6,16,128,20_000_000,5,'20M'),(260,9,0,128,20_000_000,8,'exceed128')]
        for vocab,count,cal,hard,scalars,reads,message in settings:
            rec={'model':self.source,'path':self.edit,'frames':[{}]*16};trajectory=([{'logits':[0.],'target':2} for _ in range(16)],{}, {},'same');cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]*16}]*count
            with mock.patch('gguf_debugger.float_ffn._recording',return_value=rec),mock.patch('gguf_debugger.float_ffn._layout',return_value=({'hidden':64,'vocab':vocab},None)),mock.patch('gguf_debugger.float_ffn._trajectory',return_value=trajectory) as reader:
                with self.assertRaisesRegex(ValueError,message):plan_float_ffn(cases,self.root/'bad.json',self.allowed,max_trace_count=24,max_hard_points=hard,max_source_logits=scalars,calibration_trace_files=['x']*cal)
                self.assertEqual(reader.call_count,reads)

    def test_default_and_explicit_legacy_limits_omit_new_fields_and_retain_identical_receipt(self):
        p=plan_float_ffn(self.cases,self.root/'legacy.json',self.allowed,_full=True,columns=[0,1]);q=plan_float_ffn(self.cases,None,self.allowed,_full=True,columns=[0,1],max_hard_points=96,max_source_logits=16_000_000,retained_responses=None)
        self.assertEqual(p,q);self.assertNotIn('max_hard_points',p['inputs']);self.assertNotIn('max_source_logits',p['inputs']);self.assertNotIn('retained_responses',p['inputs'])

    def test_exact_retained_response_is_checked_and_recomputed_not_reselected(self):
        baseline=plan_float_ffn(self.cases,None,self.allowed,_full=True,columns=[0,1],direction_mode='target_minus_source');value=math.nextafter(baseline['factors'][0]['boost'],math.inf)
        p=plan_float_ffn(self.cases,self.root/'retained.json',self.allowed,columns=[0,1],direction_mode='target_minus_source',retained_responses={'2':value});raw=json.loads(Path(p['recording_file']).read_text());self.assertEqual(raw['factors'][0]['boost'].hex(),value.hex());self.assertEqual(raw['factors'][0]['response_selection'],'explicit_retained_scalar');self.assertEqual(p['candidate_sha256'],baseline['candidate_sha256'])
        exported=export_float_ffn(p['recording_file'],self.root/'retained.gguf',self.allowed);self.assertEqual(exported['sha256'],p['candidate_sha256'])
        raw['inputs']['retained_responses']['2']=value+.125;path=Path(p['recording_file']);path.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,'differs'):export_float_ffn(path,self.root/'tampered.gguf',self.allowed)
        with self.assertRaisesRegex(ValueError,'strict source-derived'):plan_float_ffn(self.cases,self.root/'boundary.json',self.allowed,columns=[0,1],direction_mode='target_minus_source',retained_responses={'2':baseline['factors'][0]['response_interval']['lower_bound']})
        with self.assertRaisesRegex(ValueError,'absent'):plan_float_ffn(self.cases,self.root/'absent.json',self.allowed,columns=[0,1],direction_mode='target_minus_source',retained_responses={'3':value})

    def test_invalid_optins_refuse_before_any_recording_or_publication(self):
        invalid=[{'max_hard_points':97},{'max_hard_points':True},{'max_source_logits':20_000_001},{'max_source_logits':20e6},{'max_trace_count':23},{'retained_responses':{'2':2.}},{'direction_mode':'target_minus_source','retained_responses':{}},{'direction_mode':'target_minus_source','retained_responses':{'02':2.}},{'direction_mode':'target_minus_source','retained_responses':{'2':float('nan')}},{'direction_mode':'target_minus_source','retained_responses':{'2':True}}]
        with mock.patch('gguf_debugger.float_ffn._recording',side_effect=AssertionError('must not read')):
            for i,kw in enumerate(invalid):
                with self.subTest(kw=kw),self.assertRaises(ValueError):plan_float_ffn(self.cases,self.root/f'invalid{i}.json',self.allowed,**kw)
        p=plan_float_ffn(self.cases,self.root/'receipt.json',self.allowed)
        for key,value in (('max_hard_points',129),('max_source_logits',20_000_001),('max_trace_count',23)):
            a=json.loads(Path(p['recording_file']).read_text());a['inputs'][key]=value;path=self.root/f'{key}.json';path.write_text(json.dumps(a))
            with mock.patch.object(diagnostic,'_recording',side_effect=AssertionError('must not read')),self.assertRaisesRegex(ValueError,'bounded existing'):diagnostic.explain_ffn_identifiability(path,self.allowed)

    def test_full_rank108_metric_matches_independent_KKT_solution_and_diagnostic_nullity(self):
        import numpy as np
        from gguf_debugger.metric_response import solve_metric_response
        from gguf_debugger.response_identifiability import response_identifiability
        a=np.eye(128)[:108];b=np.arange(1,109,dtype=float)/109;cal=np.ones((1,128));strength=7.
        with self.assertRaises(ValueError):solve_metric_response(a.tolist(),b.tolist(),cal.tolist(),strength,max_constraints=96)
        solution,geometry=solve_metric_response(a.tolist(),b.tolist(),cal.tolist(),strength,max_constraints=128)
        normalized=cal/np.linalg.norm(cal);g=np.eye(128)+strength*(normalized.T@normalized);inverse_rows=np.linalg.solve(g,a.T);expected=inverse_rows@np.linalg.solve(a@inverse_rows,b)
        self.assertLess(float(np.max(np.abs(np.asarray(solution)-expected))),1e-12);self.assertEqual(geometry['joint_rank'],108)
        with self.assertRaises(ValueError):response_identifiability(a.tolist(),b.tolist(),solution,cal.tolist(),strength)
        proof=response_identifiability(a.tolist(),b.tolist(),solution,cal.tolist(),strength,max_constraints=128)
        self.assertEqual(proof['numerical_rank'],108);self.assertEqual(proof['nullity'],20)

    def test_actual_MCP_exposes108point_export_and_diagnostic_contract(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        cases=self.complete_cases()
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();answer=await session.call_tool('model_plan_float_ffn_response',{'cases':cases,'columns':[0,1],'max_trace_count':24,'max_hard_points':128,'max_source_logits':20_000_000,'direction_mode':'target_minus_source','retained_responses':{'2':2.75}});self.assertFalse(answer.isError,answer.content);p=answer.structuredContent;self.assertEqual(p['hard_points'],108)
                    exported=await session.call_tool('model_export_float_ffn_response',{'recording_file':p['recording_file']});self.assertFalse(exported.isError,exported.content);self.assertEqual(exported.structuredContent['sha256'],p['candidate_sha256'])
                    for i in range(2):
                        answer=await session.call_tool('model_explain_ffn_response_identifiability',{'recording_file':p['recording_file'],'query_trace_file':str(self.control)});self.assertFalse(answer.isError,answer.content);report=answer.structuredContent;self.assertEqual(report['geometry']['constraint_rows'],108);self.assertEqual(report['verification_cache']['hit'],bool(i))
        asyncio.run(run())
