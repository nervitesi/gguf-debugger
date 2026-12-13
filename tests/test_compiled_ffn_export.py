"""Deterministic compiled export keeps proof guards live until atomic publication."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from fixture_compiled_ffn import build
import gguf_debugger.compiled_ffn_export as exporter
import gguf_debugger.compiled_ffn_proof as compiled
import gguf_debugger.ffn_identifiability as ident
from gguf_debugger.last_ffn import sha
from gguf_debugger.reader import GGUF


class CompiledFFNExportTests(unittest.TestCase):
    trace=fixtures.HalfFFNTests.trace
    allowed=fixtures.HalfFFNTests.allowed

    def setUp(self):
        fixtures.HalfFFNTests.setUp(self);ident._clear_verified_proofs()

    def test_both_methods_export_exact_hash_from_source_only_cold_warm_and_forced_cold(self):
        original=self.source.read_bytes()
        for method in compiled.METHODS:
            path=build(self,method,method);receipt=json.loads(path.read_text())
            for i,reuse in enumerate((True,True,False)):
                out=self.root/(method+str(i)+'.gguf')
                report=exporter.export_compiled_ffn(path,out,self.allowed,reuse_verified_receipt=reuse)
                self.assertEqual(sha(out),receipt['candidate_sha256']);self.assertEqual(out.stat().st_size,receipt['candidate_bytes'])
                self.assertEqual(report['verification_cache']['hit'],i==1)
                self.assertTrue(report['compiled_certificate_verified']);self.assertFalse(report['receipt_recomputed_exactly'])
                self.assertFalse(report['new_weight_fit']);self.assertFalse(report['native_effect_verified'])
                with GGUF(out) as model:self.assertTrue(model.validate()['complete'])
        self.assertEqual(original,self.source.read_bytes())

    def test_existing_and_dangling_outputs_refused_before_expensive_proof(self):
        path=build(self,compiled.FREE,'clobber');out=self.root/'existing.gguf';out.write_bytes(b'keep')
        alias=self.root/'dangling.gguf';alias.symlink_to(self.root/'absent')
        with mock.patch.object(exporter,'_explain_ffn_identifiability',side_effect=AssertionError('must not verify')):
            for target in (out,alias,self.source):
                with self.assertRaises(FileExistsError):exporter.export_compiled_ffn(path,target,self.allowed)
        self.assertEqual(out.read_bytes(),b'keep');self.assertTrue(alias.is_symlink())

    def test_legacy_and_forged_candidate_refused_without_model(self):
        path=build(self,compiled.FREE,'forge');a=json.loads(path.read_text());out=self.root/'no-forge.gguf'
        with self.assertRaisesRegex(ValueError,'compiled'):exporter.export_compiled_ffn(a['original_response_receipt'],out,self.allowed)
        a['candidate_sha256']='0'*64;path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'candidate SHA'):exporter.export_compiled_ffn(path,out,self.allowed)
        self.assertFalse(out.exists())

    def test_every_dependency_mutated_at_final_publication_refuses_and_cleans_temp(self):
        for kind in ('receipt','parent','plan','sidecar','source'):
            with self.subTest(kind=kind):
                path=build(self,compiled.SCALE,kind);a=json.loads(path.read_text())
                ident.explain_ffn_identifiability(path,self.allowed)
                target={'receipt':path,'parent':Path(a['original_response_receipt']),'plan':Path(a['direction_plan_file']),
                        'sidecar':Path(str(self.control)+'.data.bin'),'source':self.source}[kind]
                original=target.read_bytes();st=target.stat();out=self.root/(kind+'-refused.gguf');real=exporter.export_mixed_ffn_values
                def race(*args,**kwargs):
                    guard=kwargs['pre_publish']
                    def mutate():
                        target.write_bytes(original+b' ');os.utime(target,ns=(st.st_atime_ns,st.st_mtime_ns));guard()
                    kwargs['pre_publish']=mutate;return real(*args,**kwargs)
                try:
                    with mock.patch.object(exporter,'export_mixed_ffn_values',side_effect=race):
                        with self.assertRaisesRegex(ValueError,'changed|resolution'):exporter.export_compiled_ffn(path,out,self.allowed)
                    self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.*.tmp')))
                finally:target.write_bytes(original)

    def test_receipt_alias_retargeted_at_publication_and_current_root_denial_refuse(self):
        path=build(self,compiled.FREE,'alias');ident.explain_ffn_identifiability(path,self.allowed)
        alias=self.root/'receipt-alias.json';alias.symlink_to(path);other=self.root/'identical-receipt.json';shutil.copyfile(path,other)
        real=exporter.export_mixed_ffn_values;out=self.root/'no-alias.gguf'
        def race(*args,**kwargs):
            guard=kwargs['pre_publish']
            def retarget():alias.unlink();alias.symlink_to(other);guard()
            kwargs['pre_publish']=retarget;return real(*args,**kwargs)
        with mock.patch.object(exporter,'export_mixed_ffn_values',side_effect=race):
            with self.assertRaisesRegex(ValueError,'resolution changed'):exporter.export_compiled_ffn(alias,out,self.allowed)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.*.tmp')))
        plan=Path(json.loads(path.read_text())['direction_plan_file'])
        def denied(p):
            p=self.allowed(p)
            if p==plan:raise ValueError('root denied')
            return p
        with self.assertRaisesRegex(ValueError,'root denied'):exporter.export_compiled_ffn(path,out,denied)
        self.assertFalse(out.exists())

    def test_writer_hash_mismatch_cannot_publish(self):
        path=build(self,compiled.SCALE,'writer-hash');out=self.root/'no-hash.gguf';real=exporter.export_mixed_ffn_values
        def wrong(*args,**kwargs):kwargs['expected_sha256']='0'*64;return real(*args,**kwargs)
        with mock.patch.object(exporter,'export_mixed_ffn_values',side_effect=wrong):
            with self.assertRaisesRegex(ValueError,'candidate SHA'):exporter.export_compiled_ffn(path,out,self.allowed)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.*.tmp')))

    def test_actual_MCP_exports_both_methods_and_legacy_tool_remains_separate(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        paths=[build(self,m,'mcp-'+m) for m in compiled.METHODS]
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize()
                    tools=await session.list_tools();self.assertIn('model_export_float_ffn_response',[t.name for t in tools.tools])
                    for path in paths:
                        answer=await session.call_tool('model_export_compiled_ffn_response',{'recording_file':str(path),'reuse_verified_receipt':False})
                        self.assertFalse(answer.isError,answer.content);r=answer.structuredContent
                        self.assertEqual(sha(r['file']),json.loads(path.read_text())['candidate_sha256']);self.assertTrue(r['compiled_certificate_verified'])
                    bad=await session.call_tool('model_export_compiled_ffn_response',{'recording_file':json.loads(paths[0].read_text())['original_response_receipt']})
                    self.assertTrue(bad.isError)
        asyncio.run(run());self.assertEqual(len(list((self.root/'work').glob('*.gguf'))),2)
