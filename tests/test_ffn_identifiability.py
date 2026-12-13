import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn
from gguf_debugger.ffn_identifiability import explain_ffn_identifiability


class FFNIdentifiabilityTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    trace=fixtures.HalfFFNTests.trace
    allowed=fixtures.HalfFFNTests.allowed

    def plan(self):
        cal=self.trace('calibration',[1,0,1]+[0]*61)
        return plan_float_ffn(self.cases,self.root/'receipt.json',self.allowed,columns=[0,1,2],calibration_trace_files=[str(cal)])

    def test_source_bound_query_bounds_cells_and_atomic_report_without_model_export(self):
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61);before=list(self.root.glob('*.gguf'));out=self.root/'report.json'
        r=explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q),weight_row=0,token_a=0,token_b=2,output=out)
        self.assertEqual(r,json.loads(out.read_text()));self.assertTrue(r['receipt_recomputed_exactly']);self.assertFalse(r['new_weight_plan']);self.assertEqual(before,list(self.root.glob('*.gguf')))
        g=r['geometry'];self.assertEqual((g['numerical_rank'],g['nullity']),(2,1));self.assertFalse(g['query']['retained_system_identifies_query']);self.assertGreater(g['query']['half_width'],0)
        self.assertAlmostEqual(g['query']['minimum_response'],2.75/501)
        cell=g['weight_cells']['cells'][0];self.assertEqual(cell['column'],2);self.assertEqual(cell['source_weight'],0.)
        self.assertLess(cell['planned_F32_weight'],0.);self.assertIn('source_byte_offset',cell)
        pair=g['query']['token_pair'];self.assertEqual(pair['orientation'],'b_minus_a');self.assertLess(pair['unrounded_pre_RMS_gap_interval'][1],0.)
        with self.assertRaises(FileExistsError):explain_ffn_identifiability(p['recording_file'],self.allowed,output=out)

    def test_query_on_preserved_recorded_coordinate_is_identified(self):
        p=self.plan();r=explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(self.edit));q=r['geometry']['query']
        self.assertTrue(q['retained_system_identifies_query']);self.assertAlmostEqual(q['minimum_response'],2.75);self.assertLess(q['half_width'],1e-9)

    def test_modified_receipt_and_stale_model_cannot_publish(self):
        p=self.plan();path=Path(p['recording_file']);a=json.loads(path.read_text());a['factors'][0]['solution'][0]+=.1;path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'differs'):explain_ffn_identifiability(path,self.allowed,output=self.root/'bad.json')
        self.assertFalse((self.root/'bad.json').exists())
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+259*32*4);f.write(struct.pack('<f',.125))
        with self.assertRaises(ValueError):explain_ffn_identifiability(path,self.allowed)

    def test_query_unused_logit_tampering_is_not_hidden_by_pair_selection(self):
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61);logits=Path(str(q)+'.logits.bin');data=bytearray(logits.read_bytes());struct.pack_into('<f',data,259*4,.125);logits.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'reconstruction'):explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q),token_a=0,token_b=2)
        struct.pack_into('<f',data,259*4,float('nan'));logits.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q))

    def test_late_query_mutation_rejected_before_atomic_publication(self):
        import gguf_debugger.ffn_identifiability as module
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61);original=module._publish;out=self.root/'race.json'
        def race(*args):
            file=Path(str(q)+'.data.bin');stamp=file.stat();raw=bytearray(file.read_bytes());raw[-1]^=1;file.write_bytes(raw);os.utime(file,ns=(stamp.st_atime_ns,stamp.st_mtime_ns));return original(*args)
        with mock.patch.object(module,'_publish',side_effect=race):
            with self.assertRaisesRegex(ValueError,'changed'):explain_ffn_identifiability(p['recording_file'],self.allowed,query_trace_file=str(q),output=out)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.race.json.*.tmp')))

    def test_bad_parameters_missing_dependency_and_outside_roots_refuse(self):
        for kw in ({'frame_index':True},{'frame_index':16},{'top_k':65},{'relative_slack':float('nan')},{'weight_row':True},{'target_token_id':-1},{'token_a':1},{'frame_index':1}):
            with self.assertRaises(ValueError):explain_ffn_identifiability('missing',self.allowed,**kw)
        with mock.patch.dict(sys.modules,{'numpy':None}):
            with self.assertRaisesRegex(ValueError,'optional NumPy'):explain_ffn_identifiability('missing',self.allowed)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'outside.json';f.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Outside'):explain_ffn_identifiability(f,self.allowed)
        p=self.plan()
        with self.assertRaises(ValueError):explain_ffn_identifiability(p['recording_file'],self.allowed,weight_row=32)
        with self.assertRaises(ValueError):explain_ffn_identifiability(p['recording_file'],self.allowed,target_token_id=259)

    def test_actual_MCP_report_is_persisted_and_no_new_model_is_written(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        p=self.plan();q=self.trace('query',[1,0,1]+[0]*61)
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();r=await s.call_tool('model_explain_ffn_response_identifiability',{'recording_file':p['recording_file'],'query_trace_file':str(q),'weight_row':0,'token_a':0,'token_b':2});self.assertFalse(r.isError,r.content);data=r.structuredContent
                    self.assertEqual(data,json.loads(Path(data['identifiability_report_file']).read_text()));self.assertEqual(data['geometry']['nullity'],1);self.assertFalse(data['new_native_execution'])
        asyncio.run(run());self.assertFalse(list((self.root/'work').glob('*.gguf')))

    def test_multiple_factors_require_selection_and_keep_others_fixed(self):
        with self.source.open('r+b') as f:f.seek(self.tensors['output.weight']['file_offset']+(3*32+1)*4);f.write(struct.pack('<f',1.))
        self.edit=self.trace('new-edit',[1]+[0]*63);self.control=self.trace('new-control',[0,1]+[0]*62);second=self.trace('other-target',[0,0,1]+[0]*61)
        cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]},{'trace_file':str(self.control),'role':'preserve'},{'trace_file':str(second),'role':'edit','target_token_ids':[3]}]
        p=plan_float_ffn(cases,self.root/'multiple.json',self.allowed,columns=[0,1,2])
        with self.assertRaisesRegex(ValueError,'Select target'):explain_ffn_identifiability(p['recording_file'],self.allowed)
        r=explain_ffn_identifiability(p['recording_file'],self.allowed,target_token_id=3);self.assertEqual(r['other_factors_held_fixed'],1);self.assertEqual(r['geometry']['nullity'],0)
