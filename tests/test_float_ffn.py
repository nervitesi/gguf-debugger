import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest import mock

import test_half_ffn as fixtures
from gguf_debugger.float_ffn import plan_float_ffn,export_float_ffn
from gguf_debugger.last_ffn import sha
from gguf_debugger.mixed_ffn import preview_mixed_ffn,export_mixed_ffn_values


class FloatFFNTests(unittest.TestCase):
    setUp=fixtures.HalfFFNTests.setUp
    trace=fixtures.HalfFFNTests.trace
    allowed=fixtures.HalfFFNTests.allowed

    def plan(self,**kw):
        return plan_float_ffn(self.cases,self.root/'receipt.json',self.allowed,columns=[0,1],**kw)

    def sequence(self):
        path=self.root/'sequence.jsonl';first=[json.loads(v) for v in self.edit.read_text().splitlines()];second=[json.loads(v) for v in self.control.read_text().splitlines()]
        raw=Path(str(self.edit)+'.data.bin').read_bytes();other=Path(str(self.control)+'.data.bin').read_bytes();run=first[0];run.update(run_id='sequence',replay_token_ids=[2],logits_file=path.name+'.logits.bin');events=[run]
        for index,original in enumerate((first,second)):
            for event in original[1:-1]:
                event=deepcopy(event)
                if event['event']=='tensor':
                    event.update(run_id='sequence',phase='prefill' if index==0 else 'decode',token_position_start=index,token_position_end_exclusive=index+1,data_file=path.name+'.data.bin')
                    if index:event['data_offset_bytes']+=len(raw)
                elif event['event']=='logits':event.update(phase='prefill' if index==0 else 'decode',input_position=index,input_token_id=4 if index==0 else 2,offset_bytes=index*260*4)
                events.append(event)
        events.append({'event':'summary','status':'completed'});path.write_text(''.join(json.dumps(v)+'\n' for v in events));Path(str(path)+'.data.bin').write_bytes(raw+other)
        Path(str(path)+'.logits.bin').write_bytes(Path(str(self.edit)+'.logits.bin').read_bytes()+Path(str(self.control)+'.logits.bin').read_bytes());return path

    def test_plan_previews_actual_export_sha_and_preserves_other_payloads(self):
        r=self.plan();self.assertFalse(list(self.root.glob('*response.gguf')));self.assertEqual(r['edit_points'],1);self.assertEqual(r['preserve_points'],1)
        result=export_float_ffn(r['recording_file'],self.root/'response.gguf',self.allowed)
        self.assertEqual(result['sha256'],r['candidate_sha256']);self.assertEqual(sha(result['file']),r['candidate_sha256'])
        self.assertTrue(result['receipt_recomputed']);self.assertFalse(result['native_effect_verified']);self.assertTrue(result['metadata_bytes_identical'])
        with self.assertRaises(FileExistsError):export_float_ffn(r['recording_file'],self.root/'response.gguf',self.allowed)

    def test_per_frame_auto_preserves_already_correct_decode(self):
        case={'trace_file':str(self.sequence()),'role':'edit','target_token_ids':[2,0]}
        r=plan_float_ffn([case],self.root/'auto.json',self.allowed,columns=[0,1]);self.assertEqual(r['edit_points'],1);self.assertEqual(r['preserve_points'],1)
        self.assertEqual(r['cases'][0]['frame_roles'],['edit','preserve']);self.assertEqual(r['factor_count'],1)
        case['frame_roles']=['preserve','auto']
        with self.assertRaisesRegex(ValueError,'source argmax'):plan_float_ffn([case],self.root/'wrong.json',self.allowed,columns=[0,1])

    def test_no_auto_edits_refuses_unneeded_model(self):
        with self.assertRaisesRegex(ValueError,'auto may find no edits'):
            plan_float_ffn([{'trace_file':str(self.control),'role':'edit','target_token_ids':[0]}],self.root/'noop.json',self.allowed,columns=[0,1])
        self.assertFalse((self.root/'noop.json').exists())

    def test_calibration_metric_and_hash_bound_prefill(self):
        cal=self.trace('calibration',[1,0,1]+[0]*61)
        r=plan_float_ffn(self.cases,self.root/'cal.json',self.allowed,columns=[0,1,2],calibration_trace_files=[str(cal)])
        a=json.loads(Path(r['recording_file']).read_text());g=a['factors'][0]['metric_geometry']
        self.assertLess(g['calibration_response_rms'],g['baseline_calibration_response_rms']);self.assertEqual(r['calibration_points'],1)
        with self.assertRaisesRegex(ValueError,'prefill-only'):
            plan_float_ffn(self.cases,self.root/'bad-cal.json',self.allowed,columns=[0,1],calibration_trace_files=[str(self.sequence())])

    def test_modified_factors_roles_and_planned_sha_cannot_export(self):
        r=self.plan();path=Path(r['recording_file']);original=json.loads(path.read_text())
        for change in ('factor','role','sha'):
            a=deepcopy(original)
            if change=='factor':a['factors'][0]['solution'][0]+=.01
            elif change=='role':a['cases'][0]['frame_roles']=['preserve']
            else:a['candidate_sha256']='0'*64
            path.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError,'differs'):export_float_ffn(path,self.root/(change+'.gguf'),self.allowed)
            self.assertFalse((self.root/(change+'.gguf')).exists())

    def test_snapshot_content_change_even_with_restored_stat_is_rejected(self):
        r=self.plan();data=Path(str(self.edit)+'.data.bin');stamp=data.stat();raw=bytearray(data.read_bytes());events=[json.loads(v) for v in self.edit.read_text().splitlines()];e=next(v for v in events if v.get('name')=='ffn_swiglu-0')
        struct.pack_into('<f',raw,e['data_offset_bytes']+3*4,.125);data.write_bytes(raw);os.utime(data,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'differs'):export_float_ffn(r['recording_file'],self.root/'stale.gguf',self.allowed)
        self.assertFalse((self.root/'stale.gguf').exists())

    def test_snapshot_change_after_recompute_is_rejected_before_publication(self):
        import gguf_debugger.float_ffn as module
        r=self.plan();original=module.export_mixed_ffn_values
        def race(*args,**kw):
            data=Path(str(self.control)+'.data.bin');raw=bytearray(data.read_bytes());raw[0]^=1;data.write_bytes(raw)
            return original(*args,**kw)
        with mock.patch.object(module,'export_mixed_ffn_values',side_effect=race):
            with self.assertRaisesRegex(ValueError,'snapshot changed'):export_float_ffn(r['recording_file'],self.root/'race.gguf',self.allowed)
        self.assertFalse((self.root/'race.gguf').exists())

    def test_preview_creates_no_model_and_wrong_hash_cannot_publish(self):
        r=self.plan();a=json.loads(Path(r['recording_file']).read_text());patch={'schema':1,'method':'mixed_last_ffn_f32_v70','source_sha256':a['source_sha256'],'tensor':a['certificate']['down'],'columns':a['columns'],'factors':a['factors']}
        preview=preview_mixed_ffn(self.source,patch);self.assertEqual(preview['sha256'],r['candidate_sha256']);self.assertFalse(preview['new_model_file_written'])
        with self.assertRaisesRegex(ValueError,'before publication'):export_mixed_ffn_values(self.source,patch,self.root/'bad-sha.gguf',expected_sha256='0'*64)
        self.assertFalse((self.root/'bad-sha.gguf').exists())

    def test_invalid_bounds_and_missing_dependency_do_not_write_receipt(self):
        for kw in ({'calibration_strength':float('nan')},{'max_delta_l2':101.},{'score_gap':0.}):
            with self.assertRaises(ValueError):self.plan(**kw)
        for columns in ([1,0],[0,0],[64],[True]):
            with self.assertRaises(ValueError):plan_float_ffn(self.cases,self.root/'bad.json',self.allowed,columns=columns)
        with self.assertRaises(ValueError):plan_float_ffn(self.cases*9,self.root/'bad.json',self.allowed,columns=[0,1])
        with mock.patch.dict(sys.modules,{'numpy':None}):
            with self.assertRaisesRegex(ValueError,'optional numerics'):self.plan()

    def test_hard_point_and_global_source_logit_cap_checked_before_payload(self):
        for vocab,count,calibration,expected_reads,message in ((262144,3,['x']*16,2,'16M'),(260,7,[],6,'exceed96')):
            rec={'model':self.source,'path':self.edit,'frames':[{}]*16}
            def trajectory(*args):
                return ([{'logits':[0.],'target':2} for _ in range(16)],{}, {},'same')
            cases=[{'trace_file':str(self.edit),'role':'edit','target_token_ids':[2]*16} for _ in range(count)]
            with mock.patch('gguf_debugger.float_ffn._recording',return_value=rec),mock.patch('gguf_debugger.float_ffn._layout',return_value=({'hidden':64,'vocab':vocab},None)),mock.patch('gguf_debugger.float_ffn._trajectory',side_effect=trajectory) as reader:
                with self.assertRaisesRegex(ValueError,message):plan_float_ffn(cases,self.root/'bad.json',self.allowed,columns=[0,1],calibration_trace_files=calibration)
                self.assertEqual(reader.call_count,expected_reads)

    def test_actual_mcp_f32_plan_and_recomputed_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();r=await session.call_tool('model_plan_float_ffn_response',{'cases':self.cases,'columns':[0,1]});self.assertFalse(r.isError,r.content)
                    p=r.structuredContent;e=await session.call_tool('model_export_float_ffn_response',{'recording_file':p['recording_file']});self.assertFalse(e.isError,e.content)
                    self.assertEqual(e.structuredContent['sha256'],p['candidate_sha256']);self.assertTrue(e.structuredContent['receipt_recomputed'])
        asyncio.run(run())

    def test_inactive_low_ranked_source_head_change_is_still_bound(self):
        r=self.plan();stamp=self.source.stat();t=self.tensors['output.weight']
        with self.source.open('r+b') as f:f.seek(t['file_offset']+(259*32+31)*4);f.write(struct.pack('<f',.125))
        os.utime(self.source,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'Source changed|differs'):export_float_ffn(r['recording_file'],self.root/'changed-source.gguf',self.allowed)
        self.assertFalse((self.root/'changed-source.gguf').exists())

    def test_calibration_sidecar_is_bound_even_when_selected_inputs_unchanged(self):
        cal=self.trace('calibration',[1,0,1]+[0]*61)
        r=plan_float_ffn(self.cases,self.root/'cal.json',self.allowed,columns=[0,1,2],calibration_trace_files=[str(cal)])
        data=Path(str(cal)+'.data.bin');stamp=data.stat();raw=bytearray(data.read_bytes());event=next(json.loads(v) for v in cal.read_text().splitlines() if json.loads(v).get('name')=='ffn_swiglu-0')
        struct.pack_into('<f',raw,event['data_offset_bytes']+63*4,.125);data.write_bytes(raw);os.utime(data,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'differs'):export_float_ffn(r['recording_file'],self.root/'changed-cal.gguf',self.allowed)
        self.assertFalse((self.root/'changed-cal.gguf').exists())

    def test_bad_frame_roles_and_conflicting_keys_refused(self):
        for roles in ([],['unknown'],'auto'):
            cases=deepcopy(self.cases);cases[0]['frame_roles']=roles
            with self.assertRaises(ValueError):plan_float_ffn(cases,self.root/'bad.json',self.allowed,columns=[0,1])
        cases=self.cases+[{'trace_file':str(self.control),'role':'edit','target_token_ids':[2]}]
        with self.assertRaisesRegex(ValueError,'Incompatible'):plan_float_ffn(cases,self.root/'conflict.json',self.allowed,columns=[0,1])

    def test_serialized_target_and_full_logits_gates_do_not_trust_solver(self):
        for solution,message in (([0.,0.],'pre-RMS'),([2.75,.75],'protected full-vocabulary')):
            with mock.patch('gguf_debugger.float_ffn.solve_equalities',return_value=(solution,{})):
                with self.assertRaisesRegex(ValueError,message):self.plan()
            self.assertFalse((self.root/'receipt.json').exists())

    def test_already_F32_source_can_be_repaired_without_storage_change(self):
        from gguf_debugger.mixed_ffn import export_mixed_ffn
        from gguf_debugger.provenance import source_stat
        from gguf_debugger.reader import GGUF
        patch={'schema':1,'method':'mixed_last_ffn_f32_v70','source_sha256':sha(self.source),'tensor':self.tensors['blk.0.ffn_down.weight'],'columns':[0], 'factors':[{'direction':[1.]+[0.]*31,'solution':[0.]}]}
        file=self.root/'convert-patch.json';file.write_text(json.dumps(patch));converted=self.root/'source-f32.gguf';export_mixed_ffn(self.source,file,converted,conversion_only=True)
        for path in (self.edit,self.control):
            events=[json.loads(v) for v in path.read_text().splitlines()];events[0]['source_files']=[{'path':str(converted),'stat':source_stat(converted),'size_bytes':converted.stat().st_size}];path.write_text(''.join(json.dumps(v)+'\n' for v in events))
        r=self.plan();self.assertEqual(r['certificate']['down']['type'],'F32');output=self.root/'f32-repaired.gguf';e=export_float_ffn(r['recording_file'],output,self.allowed)
        self.assertEqual(e['bytes'],converted.stat().st_size)
        with GGUF(converted) as m:offset=m.tensor('blk.0.ffn_down.weight')['file_offset']
        before=converted.read_bytes();after=output.read_bytes();self.assertEqual(before[:offset],after[:offset]);self.assertEqual(before[offset+4:],after[offset+4:])
