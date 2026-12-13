import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import os
import shutil
import struct
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from fixture_compiled_ffn import build
import gguf_debugger.ffn_identifiability as ident
import gguf_debugger.compiled_ffn_proof as compiled
from gguf_debugger.ffn_response_compare import compare_ffn_responses


class CompiledFFNProofTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    trace=fixtures.HalfFFNTests.trace
    allowed=fixtures.HalfFFNTests.allowed

    def call(self,path,**extra):return ident.explain_ffn_identifiability(path,self.allowed,**extra)

    def test_both_methods_verify_source_KKT_F32_and_cache_with_no_export_or_new_solver(self):
        for method in compiled.METHODS:
            with self.subTest(method=method):
                path=build(self,method,method);before={p:p.read_bytes() for p in self.root.glob('*.gguf')}
                with mock.patch.object(compiled,'verify_compiled_receipt',wraps=compiled.verify_compiled_receipt) as verify:
                    cold=self.call(path,query_trace_file=str(self.edit),token_a=0,token_b=2,include_factor_contributions=True,weight_row=0)
                    warm=self.call(path,query_trace_file=str(self.control),token_a=0,token_b=2,include_factor_contributions=True)
                    self.assertEqual(verify.call_count,1)
                self.assertTrue(cold['compiled_certificate_verified']);self.assertFalse(cold['exact_receipt_recomputation_verified'])
                self.assertTrue(warm['verification_cache']['hit']);self.assertFalse(warm['verification_cache']['query_results_cached'])
                proof=cold['compiled_verification'];self.assertEqual(proof['whole_vocabulary_token_constraints_checked'],259)
                self.assertEqual(proof['box_constraints_checked'],2 if method==compiled.SCALE else 0)
                self.assertTrue(proof['stored_F32_candidate_hash_verified']);self.assertFalse(proof['candidate_file_read'])
                self.assertFalse(cold['model_files_modified']);self.assertFalse(cold['new_native_execution'])
                self.assertEqual(before,{p:p.read_bytes() for p in self.root.glob('*.gguf')})
                cold['compiled_verification']['direction_norms'][0]=99999
                self.assertNotEqual(self.call(path)['compiled_verification']['direction_norms'][0],99999)

    def test_forged_primal_dual_direction_response_and_candidate_hash_cannot_be_published(self):
        path=build(self,compiled.FREE,'tamper');original=json.loads(path.read_text());plan_path=Path(original['direction_plan_file']);original_plan=json.loads(plan_path.read_text())
        mutations=['parent','solution','direction','multiplier','rival','candidate','check']
        for kind in mutations:
            with self.subTest(kind=kind):
                a=deepcopy(original);plan=deepcopy(original_plan)
                if kind=='parent':a['inputs']['score_gap']=.5
                elif kind=='solution':a['factors'][0]['solution'][0]+=.1;plan['factors']=a['factors']
                elif kind=='direction':a['factors'][0]['direction'][0]+=.1;plan['factors']=a['factors']
                elif kind=='multiplier':plan['certificate']['active_constraints'][0]['multiplier']*=.5
                elif kind=='rival':plan['certificate']['active_constraints'][0]['key'][1]=2
                elif kind=='candidate':a['candidate_sha256']='0'*64
                elif kind=='check':a['checks'][0]['desired_token']=1
                plan_path.write_text(json.dumps(plan));a['direction_plan_sha256']=hashlib.sha256(plan_path.read_bytes()).hexdigest();path.write_text(json.dumps(a));out=self.root/(kind+'-rejected.json')
                with self.assertRaises((ValueError,KeyError)):self.call(path,output=out)
                self.assertFalse(out.exists())
        plan_path.write_text(json.dumps(original_plan));path.write_text(json.dumps(original))

    def test_scale_must_equal_old_direction_times_alpha_and_box_is_not_optional(self):
        path=build(self,compiled.SCALE,'scale');a=json.loads(path.read_text());plan_path=Path(a['direction_plan_file']);plan=json.loads(plan_path.read_text())
        plan['alpha'][0]=1.1;a['scale_alpha']=plan['alpha'];plan_path.write_text(json.dumps(plan));a['direction_plan_sha256']=hashlib.sha256(plan_path.read_bytes()).hexdigest();path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'box|scaling'):self.call(path)

    def test_cached_plan_mutation_with_restored_mtime_or_root_denial_is_rejected(self):
        path=build(self,compiled.FREE,'cache');self.call(path);a=json.loads(path.read_text());plan=Path(a['direction_plan_file']);old=plan.stat();blob=bytearray(plan.read_bytes());blob[-2]^=1;plan.write_bytes(blob);os.utime(plan,ns=(old.st_atime_ns,old.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'changed'):self.call(path,output=self.root/'stale.json')
        path=build(self,compiled.SCALE,'root');self.call(path);denied=json.loads(path.read_text())['original_response_receipt']
        def restricted(p):
            result=self.allowed(p)
            if result==Path(denied):raise ValueError('root denied')
            return result
        with self.assertRaisesRegex(ValueError,'root denied'):ident.explain_ffn_identifiability(path,restricted)

    def test_parent_and_plan_alias_retargeting_late_publication_cannot_leave_a_report(self):
        path=build(self,compiled.SCALE,'alias');a=json.loads(path.read_text());parent=Path(a['original_response_receipt']);alias=self.root/'parent-alias.json';alias.symlink_to(parent);a['original_response_receipt']=str(alias);path.write_text(json.dumps(a));self.call(path)
        other=self.root/'other-parent.json';shutil.copyfile(parent,other);publish=ident._publish;out=self.root/'no-alias-report.json'
        def race(*args):alias.unlink();alias.symlink_to(other);return publish(*args)
        with mock.patch.object(ident,'_publish',side_effect=race):
            with self.assertRaisesRegex(ValueError,'resolution changed'):self.call(path,output=out)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.no-alias-report.json.*.tmp')))

    def test_legacy_compiled_and_compiled_compiled_comparison_preserves_signed_conservation_and_labels(self):
        free=build(self,compiled.FREE,'free');scale=build(self,compiled.SCALE,'scaled');parent=json.loads(free.read_text())['original_response_receipt']
        for before,after in [(parent,free),(free,scale)]:
            result=compare_ffn_responses(before,after,str(self.edit),0,2,0,2,self.allowed)
            self.assertTrue(result['both_receipts_verified']);self.assertFalse(result['both_receipts_exactly_verified'])
            self.assertLess(result['sum_reconstruction_error'],1e-10);self.assertIn('after_direction_L2',result['factors'][0])
            self.assertFalse(result['serialized_candidate_files_read'])

    def test_unlisted_vocabulary_rival_cannot_hide_behind_an_unchanged_active_certificate(self):
        with self.source.open('r+b') as stream:
            for token,value in [(258,-.2),(259,.2)]:
                stream.seek(self.tensors['output.weight']['file_offset']+(token*32+1)*4);stream.write(struct.pack('<f',value))
        self.edit=self.trace('edit',[1]+[0]*63);self.control=self.trace('control',[0,1]+[0]*62)
        path=build(self,compiled.FREE,'unlisted');a=json.loads(path.read_text());plan_path=Path(a['direction_plan_file']);plan=json.loads(plan_path.read_text())
        self.assertNotIn(259,[v['key'][1] for v in plan['certificate']['active_constraints']])
        a['factors'][0]['direction'][1]=10.;plan['factors']=a['factors'];plan_path.write_text(json.dumps(plan));a['direction_plan_sha256']=hashlib.sha256(plan_path.read_bytes()).hexdigest();path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'whole-vocabulary'):self.call(path)

    def test_first_compiled_plan_changed_during_second_comparison_proof_is_rejected(self):
        import gguf_debugger.ffn_response_compare as comparison
        first=build(self,compiled.FREE,'first');second=build(self,compiled.SCALE,'second');plan=Path(json.loads(first.read_text())['direction_plan_file']);real=comparison._explain_ffn_identifiability;count=0;out=self.root/'no-composite-race.json'
        def race(*args,**kwargs):
            nonlocal count
            result=real(*args,**kwargs);count+=1
            if count==2:plan.write_text(plan.read_text()+' ')
            return result
        with mock.patch.object(comparison,'_explain_ffn_identifiability',side_effect=race):
            with self.assertRaisesRegex(ValueError,'changed'):comparison.compare_ffn_responses(first,second,str(self.edit),0,2,0,2,self.allowed,output=out)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.no-composite-race.json.*.tmp')))

    def test_compiled_source_budget_is_checked_before_parent_recomputation(self):
        with mock.patch.object(compiled.float_ffn,'_derive',side_effect=AssertionError('must not derive')):
            with self.assertRaisesRegex(ValueError,'budget'):compiled.verify_compiled_receipt({'method':compiled.FREE},self.allowed,self.source,{'width':1025,'vocab':260,'readout':{'nbytes':0}},None,None)

    def test_actual_MCP_compiled_inspection_and_legacy_comparison_persist_reports_without_models(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        path=build(self,compiled.SCALE,'mcp');parent=json.loads(path.read_text())['original_response_receipt'];before=list(self.root.glob('*.gguf'))
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize()
                    answer=await session.call_tool('model_explain_ffn_response_identifiability',{'recording_file':str(path),'query_trace_file':str(self.edit),'token_a':0,'token_b':2,'include_factor_contributions':True})
                    self.assertFalse(answer.isError,answer.content);report=answer.structuredContent;self.assertTrue(report['compiled_certificate_verified']);self.assertEqual(report,json.loads(Path(report['identifiability_report_file']).read_text()))
                    compared=await session.call_tool('model_compare_ffn_responses',{'before_recording_file':parent,'after_recording_file':str(path),'query_trace_file':str(self.edit),'target_token_id':2,'token_a':0,'token_b':2})
                    self.assertFalse(compared.isError,compared.content);report=compared.structuredContent;self.assertTrue(report['both_receipts_verified']);self.assertFalse(report['both_receipts_exactly_verified']);self.assertTrue(report['after']['verification_cache']['hit'])
                    self.assertEqual(report,json.loads(Path(report['comparison_report_file']).read_text()))
        asyncio.run(run());self.assertEqual(before,list(self.root.glob('*.gguf')));self.assertFalse(list((self.root/'work').glob('*.gguf')))

    def test_small_gradient_cannot_conceal_a_changed_low_curvature_direction(self):
        path=build(self,compiled.FREE,'weak-curvature');a=json.loads(path.read_text());plan_path=Path(a['direction_plan_file']);plan=json.loads(plan_path.read_text())
        # Output row1 has only the ridge curvature; all token constraints
        # remain unchanged. Spectral recovery still detects the changed D.
        a['factors'][0]['direction'][1]=1e-5;plan['factors']=a['factors'];plan_path.write_text(json.dumps(plan));a['direction_plan_sha256']=hashlib.sha256(plan_path.read_bytes()).hexdigest();path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'optimum reconstruction'):self.call(path)

    def test_parent_schema_bool_is_not_legacy_integer_version_one(self):
        path=build(self,compiled.FREE,'parent-schema');parent=Path(json.loads(path.read_text())['original_response_receipt']);a=json.loads(parent.read_text());a['schema']=True;parent.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'legacy contrast parent'):self.call(path)
