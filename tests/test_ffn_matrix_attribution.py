import asyncio
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import unittest
from unittest import mock
import test_ffn_contrast as fixture
from gguf_debugger.reader import GGUF
from gguf_debugger.last_ffn import sha
import gguf_debugger.ffn_matrix_attribution as attribution


class FFNMatrixAttributionTests(unittest.TestCase):
    allowed=fixture.FFNContrastTests.allowed
    trace=fixture.FFNContrastTests.trace
    candidate=fixture.FFNContrastTests.candidate
    captured=fixture.FFNContrastTests.captured

    def setUp(self):
        fixture.FFNContrastTests.setUp(self);attribution._clear_model_proofs();self.after=self.candidate()

    def call(self,**extra):
        args={'before_model_file':str(self.source),'after_model_file':str(self.after),'query_trace_file':str(self.edit),'frame_index':0,'token_a':0,'token_b':2}
        return attribution.compare_ffn_matrices(**(args|extra),allowed=self.allowed)

    def test_actual_stored_F16_F32_neuron_cell_offsets_and_RMS_conserve_scaled_gap(self):
        old={p:sha(p) for p in (self.source,self.after)};r=self.call(output=self.root/'report.json')
        self.assertEqual(r['changed_numeric_coefficients'],1);self.assertEqual(r['changed_columns'],1);self.assertAlmostEqual(r['stored_weight_pre_RMS_gap_change'],2.75)
        n=r['top_absolute_neurons'][0];self.assertEqual(n['column'],0);self.assertAlmostEqual(n['pre_RMS_pair_contribution'],2.75)
        cell=n['largest_absolute_cell_in_column'];self.assertEqual((cell['row'],cell['column']),(0,0));self.assertEqual(cell['before_byte_offset'],self.tensors['blk.0.ffn_down.weight']['file_offset'])
        self.assertEqual((r['before_dtype'],r['after_dtype']),('F16','F32'));self.assertEqual(r['before']['predicted_argmax_token_id'],0);self.assertEqual(r['after']['predicted_argmax_token_id'],2)
        self.assertLess(r['full_reference_native_logits_max_abs'],.001);self.assertLess(r['signed_conservation_error'],1e-10)
        self.assertAlmostEqual(r['weight_effect_at_before_RMS_scale']+r['RMS_scale_effect'],r['predicted_scaled_gap_change'],places=10)
        self.assertFalse(r['native_before_after_execution_verified']);self.assertFalse(r['natural_before_after_generation_verified']);self.assertTrue(r['stored_rounding_included'])
        self.assertEqual(old,{p:sha(p) for p in old});self.assertTrue((self.root/'report.json').is_file())

    def test_model_proof_cache_warm_forced_cold_and_fresh_query_arithmetic(self):
        with mock.patch.object(attribution,'_build_models',wraps=attribution._build_models) as build:
            first=self.call();first['top_absolute_neurons'][0]['activation']=999
            query=self.trace('different-query',[.5]+[0]*63);warm=self.call(query_trace_file=str(query));cold=self.call(reuse_verified_models=False)
            self.assertEqual(build.call_count,2)
        self.assertFalse(first['model_verification_cache']['hit']);self.assertTrue(warm['model_verification_cache']['hit']);self.assertFalse(cold['model_verification_cache']['hit'])
        self.assertEqual(warm['top_absolute_neurons'][0]['activation'],.5);self.assertAlmostEqual(warm['stored_weight_pre_RMS_gap_change'],1.375);self.assertFalse(warm['query_results_cached'])

    def test_third_reference_model_reconstructs_both_sides_without_their_captures(self):
        reference=self.after;query=self.captured(reference,'third-reference');other=self.root/'other.gguf';shutil.copyfile(self.after,other)
        with GGUF(other) as m:t=m.tensor('blk.0.ffn_down.weight')
        with other.open('r+b') as f:f.seek(t['file_offset']);f.write(struct.pack('<f',3.5))
        r=self.call(after_model_file=str(other),query_trace_file=str(query));self.assertEqual(r['reference_model'],str(reference))
        self.assertAlmostEqual(r['before_pre_RMS_gap'],-.75);self.assertAlmostEqual(r['after_pre_RMS_gap'],2.5);self.assertAlmostEqual(r['stored_weight_pre_RMS_gap_change'],3.25)
        swapped=self.call(before_model_file=str(other),after_model_file=str(self.source),query_trace_file=str(query));self.assertTrue(swapped['model_verification_cache']['hit']);self.assertAlmostEqual(swapped['stored_weight_pre_RMS_gap_change'],-3.25)

    def test_token_orientation_reverses_all_signed_sums_and_identical_model_is_zero(self):
        r=self.call();reverse=self.call(token_a=2,token_b=0)
        self.assertAlmostEqual(reverse['stored_weight_pre_RMS_gap_change'],-r['stored_weight_pre_RMS_gap_change'])
        same=self.call(after_model_file=str(self.source));self.assertEqual(same['changed_columns'],0);self.assertEqual(same['top_absolute_neurons'],[]);self.assertEqual(same['predicted_scaled_gap_change'],0.)

    def test_current_candidate_change_invalidates_cached_bytes_and_non_down_change_refused(self):
        self.call()
        with GGUF(self.after) as m:t=m.tensor('blk.0.ffn_down.weight');other=m.tensor('blk.0.attn_q.weight')
        with self.after.open('r+b') as f:f.seek(t['file_offset']);f.write(struct.pack('<f',3.25))
        r=self.call();self.assertFalse(r['model_verification_cache']['hit']);self.assertAlmostEqual(r['stored_weight_pre_RMS_gap_change'],3.)
        with self.after.open('r+b') as f:f.seek(other['file_offset']);f.write(struct.pack('<f',1.))
        with self.assertRaisesRegex(ValueError,'non-down tensor payloads'):self.call()

    def test_bad_graph_unused_native_logit_and_stale_source_rejected(self):
        events=[json.loads(v) for v in self.edit.read_text().splitlines()];next(e for e in events if e.get('name')=='ffn_out-0')['sources'][1]['tensor_id']=999;self.edit.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'dependency mismatch'):self.call()
        self.edit=self.trace('valid-again',[1]+[0]*63)
        with Path(str(self.edit)+'.logits.bin').open('r+b') as f:f.seek(259*4);f.write(struct.pack('<f',.25))
        with self.assertRaisesRegex(ValueError,'Full reference native logits'):self.call()
        self.edit=self.trace('valid-again2',[1]+[0]*63)
        with self.source.open('r+b') as f:f.seek(self.tensors['blk.0.attn_q.weight']['file_offset']);f.write(struct.pack('<f',1.))
        with self.assertRaisesRegex(ValueError,'Source changed'):self.call()

    def test_bounds_root_and_existing_output_refuse_without_publication(self):
        for kw in ({'frame_index':True},{'frame_index':16},{'token_a':False},{'token_a':2},{'token_b':260},{'top_k':0},{'top_k':65},{'reuse_verified_models':1}):
            with self.assertRaises(ValueError):self.call(**kw)
        with self.assertRaises(ValueError):self.call(before_model_file='/etc/passwd')
        output=self.root/'exists.json';output.write_text('keep')
        with self.assertRaises(FileExistsError):self.call(output=output)
        self.assertEqual(output.read_text(),'keep')
        with mock.patch.object(attribution,'_numpy',side_effect=ValueError('optional numerics')):
            with self.assertRaisesRegex(ValueError,'optional numerics'):self.call()

    def test_late_restored_mtime_mutation_or_alias_retarget_blocks_atomic_report(self):
        output=self.root/'bad.json';publish=attribution._publish;data=Path(str(self.edit)+'.data.bin');stamp=data.stat()
        def mutate(path,result,verify):
            raw=bytearray(data.read_bytes());raw[-1]^=1;data.write_bytes(raw);os.utime(data,ns=(stamp.st_atime_ns,stamp.st_mtime_ns));return publish(path,result,verify)
        with mock.patch.object(attribution,'_publish',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'changed'):self.call(output=output)
        self.assertFalse(output.exists());self.assertFalse(list(self.root.glob('.bad.json.*.tmp')))
        self.edit=self.trace('alias-query',[1]+[0]*63);alias=self.root/'model-alias.gguf';alias.symlink_to(self.after);copy=self.root/'copy.gguf';shutil.copyfile(self.after,copy)
        def retarget(path,result,verify):alias.unlink();alias.symlink_to(copy);return publish(path,result,verify)
        with mock.patch.object(attribution,'_publish',side_effect=retarget):
            with self.assertRaisesRegex(ValueError,'resolution changed'):self.call(after_model_file=str(alias),output=output)
        self.assertFalse(output.exists())

    def test_cache_is_bounded_and_sidecar_symlinks_current_root_policy_not_bypassed(self):
        self.call()
        with mock.patch.object(attribution,'_MAX_CACHE_BYTES',1):
            attribution._clear_model_proofs();r=self.call();self.assertFalse(r['model_verification_cache']['stored_this_call']);self.assertEqual(attribution._cache_info()['payload_bytes'],0)
        self.call()
        def denied(file):
            path=self.allowed(file)
            if path==self.after:raise ValueError('root policy denied')
            return path
        with self.assertRaisesRegex(ValueError,'root policy'):attribution.compare_ffn_matrices(str(self.source),str(self.after),str(self.edit),0,0,2,denied)
        data=Path(str(self.edit)+'.data.bin');other=self.root/'payload-copy';data.rename(other);data.symlink_to(other)
        with self.assertRaisesRegex(ValueError,'symlink'):self.call()

    def test_actual_MCP_registers_and_runs_new_tool_without_changing_old_tool(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();listed=await session.list_tools();names={t.name for t in listed.tools};self.assertIn('model_compare_ffn_matrices',names);self.assertIn('model_explain_ffn_logit_change',names)
                    result=await session.call_tool('model_compare_ffn_matrices',{'before_model_file':str(self.source),'after_model_file':str(self.after),'query_trace_file':str(self.edit),'frame_index':0,'token_a':0,'token_b':2,'top_k':1});self.assertFalse(result.isError,result.content);r=result.structuredContent
                    self.assertAlmostEqual(r['stored_weight_pre_RMS_gap_change'],2.75);self.assertFalse(r['new_native_execution']);self.assertTrue(Path(r['recording_file']).is_file())
        asyncio.run(run())

    def test_negative_unlisted_neurons_are_conserved_and_only_stored_rounding_is_used(self):
        with GGUF(self.after) as m:t=m.tensor('blk.0.ffn_down.weight')
        with self.after.open('r+b') as f:f.seek(t['file_offset']+4);f.write(struct.pack('<2f',-.5,.2))
        query=self.trace('mixed-sign-query',[1.,1.,1.]+[0.]*61);r=self.call(query_trace_file=str(query),top_k=1)
        self.assertAlmostEqual(r['positive_neuron_sum'],2.75+struct.unpack('<f',struct.pack('<f',.2))[0]);self.assertEqual(r['negative_neuron_sum'],-.5)
        self.assertLess(r['unlisted_neurons_sum'],0.);self.assertAlmostEqual(r['top_neurons_sum']+r['unlisted_neurons_sum'],r['stored_weight_pre_RMS_gap_change'])
        self.assertEqual(r['top_absolute_neurons'][0]['column'],0)

    def test_LRU_entry_limit_evicts_without_caching_queries_or_mutable_outputs(self):
        with mock.patch.object(attribution,'_MAX_CACHE_ENTRIES',1):
            self.call();self.call(after_model_file=str(self.source));r=self.call()
            self.assertFalse(r['model_verification_cache']['hit']);self.assertEqual(attribution._cache_info()['entries'],1)
