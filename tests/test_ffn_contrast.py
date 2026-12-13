import asyncio
import json
import math
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.ffn_contrast import explain_ffn_change
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn
from gguf_debugger.last_ffn import sha
from gguf_debugger.provenance import source_stat
from gguf_debugger.reader import GGUF


class FFNContrastTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    allowed=fixtures.HalfFFNTests.allowed
    trace=fixtures.HalfFFNTests.trace

    def candidate(self):
        p=plan_float_ffn(self.cases,self.root/'plan.json',self.allowed,columns=[0,1]);r=export_float_ffn(p['recording_file'],self.root/'candidate.gguf',self.allowed)
        return Path(r['file'])

    def captured(self,model,label,x=None,residual=None):
        x=x or [1]+[0]*63;residual=residual or [-1]+[0]*31;path=self.trace(label,x);events=[json.loads(v) for v in path.read_text().splitlines()]
        with GGUF(model) as m:down=m.tensor('blk.0.ffn_down.weight');head=m.tensor('output.weight')
        def matrix(t):
            with Path(model).open('rb') as f:f.seek(t['file_offset']);raw=f.read(t['nbytes'])
            return struct.unpack('<'+str(t['nbytes']//(2 if t['type']=='F16' else 4))+('e' if t['type']=='F16' else 'f'),raw)
        weights=matrix(down);readout=matrix(head);d=[math.fsum(weights[row*64+col]*x[col] for col in range(64)) for row in range(32)];y=[a+b for a,b in zip(d,residual)];scale=1/math.sqrt(sum(v*v for v in y)/32+1e-5);h=[v*scale for v in y]
        values={'ffn_inp-0':residual,'ffn_swiglu-0':x,'ffn_out-0':d,'l_out-0':y,'result_norm':h};blob=bytearray()
        for e in events:
            if e['event']=='tensor':
                e['data_offset_bytes']=len(blob);blob+=struct.pack('<'+str(len(values[e['name']]))+'f',*values[e['name']])
        events[0]['source_files']=[{'path':str(model),'stat':source_stat(model),'size_bytes':model.stat().st_size}]
        path.write_text(''.join(json.dumps(e)+'\n' for e in events));Path(str(path)+'.data.bin').write_bytes(blob);z=[math.fsum(readout[row*32+col]*h[col] for col in range(32)) for row in range(260)];Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f',*z));return path

    def explain(self,before=None,after=None,**kw):
        return explain_ffn_change(str(before or self.edit),str(after or self.after),0,0,2,self.allowed,**kw)

    def test_actual_typed_cells_conserve_gap_and_report_byte_offsets(self):
        model=self.candidate();self.after=self.captured(model,'after');r=self.explain(output=self.root/'report.json')
        self.assertEqual((r['source_dtype'],r['candidate_dtype']),('F16','F32'));self.assertEqual(r['changed_numeric_coefficients'],1)
        self.assertAlmostEqual(r['stored_weight_gap_change'],2.75);self.assertAlmostEqual(r['source_pre_RMS_gap'],-.75);self.assertAlmostEqual(r['predicted_pre_RMS_gap'],2.)
        c=r['top_absolute_cells'][0];self.assertEqual((c['row'],c['column']),(0,0));self.assertEqual(c['source_byte_offset'],self.tensors['blk.0.ffn_down.weight']['file_offset']);self.assertEqual(c['pre_RMS_gap_contribution'],2.75)
        self.assertEqual(r['positive_cell_sum']+r['negative_cell_sum'],r['stored_weight_gap_change']);self.assertLess(r['full_vocabulary_prediction_max_abs'],.001)
        self.assertAlmostEqual(r['weight_effect_at_source_scale']+r['RMS_scale_effect'],r['native_scaled_gap_change'],places=5)
        self.assertEqual(r['source_argmax_token_id'],0);self.assertEqual(r['candidate_argmax_token_id'],2);self.assertEqual(r['frame']['phase'],'prefill');self.assertFalse(r['model_files_modified']);self.assertFalse(r['individual_cell_intervention_verified']);self.assertTrue(Path(r['recording_file']).is_file())

    def test_identical_model_has_no_changed_cells_or_gap_terms(self):
        self.after=self.edit;r=self.explain();self.assertEqual(r['changed_numeric_coefficients'],0);self.assertEqual(r['top_absolute_cells'],[]);self.assertEqual(r['stored_weight_gap_change'],0.)

    def test_swapping_token_orientation_reverses_signed_contributions(self):
        model=self.candidate();self.after=self.captured(model,'after');a=self.explain();b=explain_ffn_change(str(self.edit),str(self.after),0,2,0,self.allowed)
        self.assertEqual(a['stored_weight_gap_change'],-b['stored_weight_gap_change']);self.assertEqual(a['positive_cell_sum'],-b['negative_cell_sum']);self.assertEqual(a['top_absolute_cells'][0]['pre_RMS_gap_contribution'],-b['top_absolute_cells'][0]['pre_RMS_gap_contribution'])

    def test_negative_unlisted_contributions_are_not_dropped_by_top_k(self):
        from gguf_debugger.mixed_ffn import preview_mixed_ffn,export_mixed_ffn_values
        before=self.captured(self.source,'both',[1,1]+[0]*62);t=self.tensors['blk.0.ffn_down.weight'];patch={'schema':1,'method':'dense_last_ffn_f32_v1','source_sha256':sha(self.source),'tensor':t,'columns':[0,1],'factors':[{'direction':[1]+[0]*31,'solution':[2,-1]}]};p=preview_mixed_ffn(self.source,patch);model=self.root/'signed.gguf';export_mixed_ffn_values(self.source,patch,model,expected_sha256=p['sha256']);self.after=self.captured(model,'signed-after',[1,1]+[0]*62);r=self.explain(before=before,top_k=1)
        self.assertEqual(r['stored_weight_gap_change'],1.);self.assertEqual(r['positive_cell_sum'],2.);self.assertEqual(r['negative_cell_sum'],-1.);self.assertEqual(r['top_cells_sum'],2.);self.assertEqual(r['unlisted_cells_sum'],-1.)

    def test_prompt_or_replay_context_mismatch_is_rejected(self):
        model=self.candidate();self.after=self.captured(model,'after');events=[json.loads(v) for v in self.after.read_text().splitlines()];events[0]['prompt_token_ids']=[5];next(e for e in events if e['event']=='logits')['input_token_id']=5;self.after.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'prompt and fixed replay'):self.explain()

    def test_changed_incoming_activations_or_residual_is_rejected(self):
        model=self.candidate()
        for label,x,residual in [('x',[2]+[0]*63,None),('residual',None,[-2]+[0]*31)]:
            self.after=self.captured(model,label,x,residual)
            with self.assertRaisesRegex(ValueError,'incoming activations and residual'):self.explain()

    def test_other_tensor_change_is_rejected_even_when_selected_logits_match(self):
        model=self.candidate()
        with GGUF(model) as m:t=m.tensor('blk.0.attn_q.weight')
        with model.open('r+b') as f:f.seek(t['file_offset']);f.write(struct.pack('<f',1.))
        self.after=self.captured(model,'after')
        with self.assertRaisesRegex(ValueError,'non-down tensor payloads'):self.explain()

    def test_unused_vocabulary_logit_tampering_is_detected(self):
        model=self.candidate();self.after=self.captured(model,'after');path=Path(str(self.after)+'.logits.bin')
        with path.open('r+b') as f:f.seek(259*4);f.write(struct.pack('<f',.25))
        with self.assertRaisesRegex(ValueError,'full source logits'):self.explain()

    def test_bad_graph_link_is_rejected(self):
        model=self.candidate();self.after=self.captured(model,'after');events=[json.loads(v) for v in self.after.read_text().splitlines()];next(e for e in events if e.get('name')=='ffn_out-0')['sources'][1]['tensor_id']=999;self.after.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'dependency mismatch'):self.explain()

    def test_bounds_and_missing_optional_numpy_are_checked_without_output(self):
        for frame,a,b,top in [(-1,0,2,24),(16,0,2,24),(True,0,2,24),(0,0,0,24),(0,False,2,24),(0,0,260,24),(0,0,2,0),(0,0,2,65)]:
            with self.subTest(frame=frame,a=a,b=b,top=top),self.assertRaises(ValueError):explain_ffn_change(str(self.edit),str(self.edit),frame,a,b,self.allowed,top_k=top)
        with mock.patch('gguf_debugger.ffn_contrast._numpy',side_effect=ValueError('optional numerics')):
            with self.assertRaisesRegex(ValueError,'optional numerics'):self.explain(after=self.edit)

    def test_root_stale_source_and_report_overwrite_are_rejected(self):
        model=self.candidate();self.after=self.captured(model,'after');dest=self.root/'exists.json';dest.write_text('preserve')
        with self.assertRaises(FileExistsError):self.explain(output=dest)
        self.assertEqual(dest.read_text(),'preserve')
        with self.assertRaises(ValueError):explain_ffn_change('/etc/passwd',str(self.after),0,0,2,self.allowed)
        with self.source.open('r+b') as f:f.seek(self.tensors['blk.0.attn_q.weight']['file_offset']);f.write(struct.pack('<f',1.))
        with self.assertRaisesRegex(ValueError,'Source changed'):self.explain()

    def test_late_restored_mtime_sidecar_change_cannot_publish(self):
        import gguf_debugger.ffn_contrast as module
        model=self.candidate();self.after=self.captured(model,'after');original=module._publish;data=Path(str(self.after)+'.data.bin');stamp=data.stat()
        def mutate(path,result,verify):
            raw=bytearray(data.read_bytes());raw[-1]^=1;data.write_bytes(raw);os.utime(data,ns=(stamp.st_atime_ns,stamp.st_mtime_ns));return original(path,result,verify)
        with mock.patch.object(module,'_publish',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'changed before publication'):self.explain(output=self.root/'bad.json')
        self.assertFalse((self.root/'bad.json').exists());self.assertFalse(list(self.root.glob('.*.tmp')))

    def test_report_race_is_atomic_no_clobber(self):
        import gguf_debugger.ffn_contrast as module
        model=self.candidate();self.after=self.captured(model,'after');dest=self.root/'race.json';link=os.link
        def race(src,dst):dest.write_text('another writer');return link(src,dst)
        with mock.patch.object(module.os,'link',side_effect=race):
            with self.assertRaises(FileExistsError):self.explain(output=dest)
        self.assertEqual(dest.read_text(),'another writer');self.assertFalse(list(self.root.glob('.*.tmp')))

    def test_actual_MCP_returns_signed_cells_and_saved_report(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        model=self.candidate();self.after=self.captured(model,'after')
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();result=await session.call_tool('model_explain_ffn_logit_change',{'before_trace_file':str(self.edit),'after_trace_file':str(self.after),'frame_index':0,'token_a':0,'token_b':2,'top_k':1});self.assertFalse(result.isError,result.content);r=result.structuredContent;self.assertEqual(r['stored_weight_gap_change'],2.75);self.assertTrue(Path(r['recording_file']).is_file());self.assertEqual(json.loads(Path(r['recording_file']).read_text())['stored_weight_gap_change'],2.75)
        asyncio.run(run())
