import asyncio
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import unittest
from unittest import mock
import test_ffn_identifiability as fixtures
import gguf_debugger.ffn_identifiability as module


class IdentifiabilityCacheTests(unittest.TestCase):
    trace=fixtures.FFNIdentifiabilityTests.trace
    allowed=fixtures.FFNIdentifiabilityTests.allowed
    plan=fixtures.FFNIdentifiabilityTests.plan

    def setUp(self):
        module._clear_verified_proofs();self.addCleanup(module._clear_verified_proofs)
        fixtures.FFNIdentifiabilityTests.setUp(self)

    def test_warm_and_forced_full_geometry_match_and_no_query_result_is_cached(self):
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61)
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            cold=module.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(self.edit))
            warm=module.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q),weight_row=0,token_a=0,token_b=2)
            full=module.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q),weight_row=0,token_a=0,token_b=2,reuse_verified_receipt=False)
            self.assertEqual(derive.call_count,2);self.assertFalse(cold['verification_cache']['hit']);self.assertTrue(warm['verification_cache']['hit']);self.assertFalse(full['verification_cache']['hit'])
            self.assertFalse(warm['receipt_recomputed_exactly']);self.assertTrue(warm['exact_receipt_recomputation_verified']);self.assertFalse(warm['verification_cache']['query_results_cached']);self.assertEqual(warm['geometry'],full['geometry'])
            self.assertTrue(cold['geometry']['query']['retained_system_identifies_query']);self.assertFalse(warm['geometry']['query']['retained_system_identifies_query'])

    def test_returned_mutable_report_cannot_poison_private_proof(self):
        p=self.plan();first=module.explain_ffn_identifiability(p['recording_file'],self.allowed);first['file_bindings'].clear();first['geometry']['top_coordinates'][0]['interval'][0]=123456
        second=module.explain_ffn_identifiability(p['recording_file'],self.allowed)
        self.assertTrue(second['verification_cache']['hit']);self.assertTrue(second['file_bindings']);self.assertNotEqual(second['geometry']['top_coordinates'][0]['interval'][0],123456)

    def test_fresh_hash_detects_unused_fit_activation_even_if_all_stats_appear_restored(self):
        import gguf_debugger.ffn_contrast as contrast
        p=self.plan();data=Path(str(self.edit)+'.data.bin');identity=contrast.source_stat(data);real_stat=contrast.source_stat
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            module.explain_ffn_identifiability(p['recording_file'],self.allowed);old=data.stat();raw=bytearray(data.read_bytes());raw[-1]^=1;data.write_bytes(raw);os.utime(data,ns=(old.st_atime_ns,old.st_mtime_ns))
            def restored(path):return identity if Path(path)==data else real_stat(path)
            with mock.patch.object(contrast,'source_stat',side_effect=restored):
                with self.assertRaisesRegex(ValueError,'changed'):module.explain_ffn_identifiability(p['recording_file'],self.allowed,output=self.root/'stale.json')
            self.assertEqual(derive.call_count,1)
        self.assertFalse((self.root/'stale.json').exists());self.assertEqual(module._proof_cache_info()['entries'],0)

    def test_changed_unused_fit_vocabulary_row_is_rejected(self):
        p=self.plan();module.explain_ffn_identifiability(p['recording_file'],self.allowed)
        logits=Path(str(self.edit)+'.logits.bin');raw=bytearray(logits.read_bytes());struct.pack_into('<f',raw,259*4,.125);logits.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'changed'):module.explain_ffn_identifiability(p['recording_file'],self.allowed)

    def test_changed_source_model_cannot_reuse_warm_proof(self):
        p=self.plan()
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            module.explain_ffn_identifiability(p['recording_file'],self.allowed)
            with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+259*32*4);f.write(struct.pack('<f',.125))
            with self.assertRaises(ValueError):module.explain_ffn_identifiability(p['recording_file'],self.allowed)
            self.assertEqual(derive.call_count,1)

    def test_tampered_receipt_does_not_reuse_old_proof(self):
        p=self.plan();module.explain_ffn_identifiability(p['recording_file'],self.allowed);path=Path(p['recording_file']);a=json.loads(path.read_text());a['factors'][0]['solution'][0]+=.01;path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'differs'):module.explain_ffn_identifiability(path,self.allowed)

    def test_warm_query_is_freshly_checked_and_failure_does_not_poison_fit_proof(self):
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61)
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            module.explain_ffn_identifiability(p['recording_file'],self.allowed);file=Path(str(q)+'.logits.bin');old=file.read_bytes();raw=bytearray(old);struct.pack_into('<f',raw,259*4,.125);file.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'reconstruction'):module.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q))
            file.write_bytes(old);r=module.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q));self.assertTrue(r['verification_cache']['hit']);self.assertEqual(derive.call_count,1)

    def _source_alias_plan(self):
        alias=self.root/'model-alias.gguf';alias.symlink_to(self.source)
        for path in (self.edit,self.control):
            events=[json.loads(v) for v in path.read_text().splitlines()];events[0]['source_files'][0]['path']=str(alias);path.write_text(''.join(json.dumps(v)+'\n' for v in events))
        return alias,self.plan()

    def test_cached_native_source_indirection_cannot_change_with_old_canonical_bytes_intact(self):
        alias,p=self._source_alias_plan()
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            module.explain_ffn_identifiability(p['recording_file'],self.allowed);other=self.root/'different-source.gguf';shutil.copyfile(self.source,other);alias.unlink();alias.symlink_to(other)
            with self.assertRaisesRegex(ValueError,'resolution changed'):module.explain_ffn_identifiability(p['recording_file'],self.allowed)
            self.assertEqual(derive.call_count,1)

    def test_cached_sidecar_symlinks_and_restricted_roots_are_rejected(self):
        p=self.plan();module.explain_ffn_identifiability(p['recording_file'],self.allowed);data=Path(str(self.edit)+'.data.bin')
        def restricted(f):
            path=self.allowed(f)
            if path==data:raise ValueError('root denied after warmup')
            return path
        with self.assertRaisesRegex(ValueError,'root denied'):module.explain_ffn_identifiability(p['recording_file'],restricted)
        # Rewarm with original root then replace a sidecar by an otherwise identical symlink.
        module.explain_ffn_identifiability(p['recording_file'],self.allowed);copy=self.root/'data-copy.bin';shutil.copyfile(data,copy);data.unlink();data.symlink_to(copy)
        with self.assertRaisesRegex(ValueError,'symlink'):module.explain_ffn_identifiability(p['recording_file'],self.allowed)

    def test_fit_changes_during_cold_capture_never_enter_cache(self):
        p=self.plan();original=module._trajectory;changed=False
        def mutate(*args,**kw):
            nonlocal changed
            result=original(*args,**kw)
            if not changed:
                changed=True;file=Path(str(self.control)+'.data.bin');raw=bytearray(file.read_bytes());raw[-1]^=1;file.write_bytes(raw)
            return result
        with mock.patch.object(module,'_trajectory',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'changed'):module.explain_ffn_identifiability(p['recording_file'],self.allowed)
        self.assertEqual(module._proof_cache_info()['entries'],0)

    def test_warm_late_publication_mutation_refuses_without_partial_report(self):
        p=self.plan();module.explain_ffn_identifiability(p['recording_file'],self.allowed);original=module._publish;out=self.root/'late.json'
        def mutate(*args):
            file=Path(str(self.control)+'.data.bin');raw=bytearray(file.read_bytes());raw[-1]^=1;file.write_bytes(raw);return original(*args)
        with mock.patch.object(module,'_publish',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'changed'):module.explain_ffn_identifiability(p['recording_file'],self.allowed,output=out)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.late.json.*.tmp')))

    def test_query_source_alias_change_at_publication_is_detected_on_cache_hit(self):
        p=self.plan();module.explain_ffn_identifiability(p['recording_file'],self.allowed)
        q=self.trace('aliased-query',[1,0,1]+[0]*61);alias=self.root/'query-model-alias.gguf';alias.symlink_to(self.source)
        events=[json.loads(v) for v in q.read_text().splitlines()];events[0]['source_files'][0]['path']=str(alias);q.write_text(''.join(json.dumps(v)+'\n' for v in events))
        other=self.root/'other-query-model.gguf';shutil.copyfile(self.source,other);original=module._publish;out=self.root/'query-alias-race.json'
        def mutate(*args):
            alias.unlink();alias.symlink_to(other);return original(*args)
        with mock.patch.object(module,'_publish',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'resolution changed'):module.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q),output=out)
        self.assertFalse(out.exists())

    def test_lru_eviction_payload_bound_and_changed_verifier_identity(self):
        p=self.plan();original=Path(p['recording_file']);copies=[]
        for i in range(3):
            path=self.root/('receipt-copy'+str(i)+'.json');shutil.copyfile(original,path);copies.append(path)
        with mock.patch.object(module,'_CACHE_MAX_ENTRIES',2),mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            for path in copies:module.explain_ffn_identifiability(path,self.allowed)
            self.assertEqual(module._proof_cache_info()['entries'],2)
            r=module.explain_ffn_identifiability(copies[0],self.allowed);self.assertFalse(r['verification_cache']['hit']);self.assertEqual(derive.call_count,4)
        module._clear_verified_proofs()
        with mock.patch.object(module,'_CACHE_MAX_BYTES',1),mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            for _ in range(2):r=module.explain_ffn_identifiability(original,self.allowed);self.assertFalse(r['verification_cache']['stored_this_call'])
            self.assertEqual(derive.call_count,2);self.assertEqual(module._proof_cache_info()['payload_bytes'],0)
        module.explain_ffn_identifiability(original,self.allowed)
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            r=module.explain_ffn_identifiability(original,self.allowed);self.assertFalse(r['verification_cache']['hit']);self.assertEqual(derive.call_count,1)

    def test_parallel_warm_queries_keep_independent_budget_results(self):
        from concurrent.futures import ThreadPoolExecutor
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61)
        with mock.patch.object(module,'_derive',wraps=module._derive) as derive:
            module.explain_ffn_identifiability(p['recording_file'],self.allowed)
            def run(slack):return module.explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q),relative_slack=slack)
            with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(run,[.01,.1]))
            self.assertEqual(derive.call_count,1);self.assertTrue(all(v['verification_cache']['hit'] for v in results));self.assertAlmostEqual(results[1]['geometry']['query']['half_width']/results[0]['geometry']['query']['half_width'],10**.5)

    def test_real_MCP_cached_retry_and_forced_full_are_distinguished(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61)
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();reports=[]
                    for reuse in (True,True,False):
                        result=await s.call_tool('model_explain_ffn_response_identifiability',{'recording_file':p['recording_file'],'query_trace_file':str(q),'reuse_verified_receipt':reuse});self.assertFalse(result.isError,result.content);reports.append(result.structuredContent)
                    self.assertEqual([v['verification_cache']['hit'] for v in reports],[False,True,False]);self.assertEqual(reports[0]['geometry'],reports[1]['geometry']);self.assertEqual(reports[1]['geometry'],reports[2]['geometry'])
                    for v in reports:self.assertEqual(v,json.loads(Path(v['identifiability_report_file']).read_text()))
        asyncio.run(run());self.assertFalse(list((self.root/'work').glob('*.gguf')))
