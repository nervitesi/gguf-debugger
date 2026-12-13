import asyncio
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_llama
from gguf_debugger.reader import GGUF
from gguf_debugger.provenance import source_stat
from gguf_debugger.last_ffn import plan_last_ffn,export_last_ffn


class LastFFNTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.source=write_tiny_llama(self.root/'source.gguf')
        with GGUF(self.source) as model:self.tensors={t['name']:t for t in model.tensors(limit=100)['items']}
        with self.source.open('r+b') as f:
            # A nonzero internal down-projection and active upstream branches
            # must NOT trigger the previous sparse zero-branch restriction.
            for name,row,col,value in [('blk.0.ffn_down.weight',0,0,.25),('blk.0.attn_q.weight',0,0,1),
                ('blk.0.ffn_up.weight',0,0,1),('blk.0.ffn_gate.weight',0,0,1),('output.weight',2,0,1)]:
                t=self.tensors[name];f.seek(t['file_offset']+4*(row*t['dimensions'][0]+col));f.write(struct.pack('<f',value))
        self.edit=self.trace('edit',[1]+[0]*63)
        self.preserve=self.trace('preserve',[0,1]+[0]*62)

    def allowed(self,p):
        p=Path(p).resolve(strict=True)
        if not p.is_relative_to(self.root):raise ValueError('Outside roots')
        return p

    def trace(self,label,x):
        path=self.root/(label+'.jsonl');d=[.25*x[0]]+[0]*31;residual=[-1]+[0]*31;y=[a+b for a,b in zip(d,residual)]
        h=[v/math.sqrt(sum(z*z for z in y)/32+1e-5) for v in y]
        records=[];payload=bytearray()
        specs=[('ffn_inp-0','ADD',residual,1,[]),('ffn_swiglu-0','GLU',x,2,[]),
            ('ffn_out-0','MUL_MAT',d,3,[{'name':'blk.0.ffn_down.weight','source_index':0,'tensor_id':4},
                {'name':'ffn_swiglu-0','source_index':1,'tensor_id':2}]),
            ('l_out-0','ADD',y,5,[{'name':'ffn_out-0','source_index':0,'tensor_id':3},
                {'name':'ffn_inp-0','source_index':1,'tensor_id':1}]),('result_norm','MUL',h,6,[])]
        for name,op,v,identity,sources in specs:
            raw=struct.pack('<'+str(len(v))+'f',*v)
            records.append({'event':'tensor','run_id':label,'name':name,'op':op,'shape':[len(v),1,1,1],'tensor_id':identity,'sources':sources,
                'phase':'prefill','token_position_end_exclusive':1,'token_position_start':0,'dtype':'f32',
                'capture_partial':False,'capture_layout':'ggml_logical_axis_0_fastest','captured_bytes':len(raw),
                'total_elements':len(v),'data_file':path.name+'.data.bin','data_offset_bytes':len(payload)})
            payload+=raw
        run={'event':'run','run_id':label,'n_predict':0,'interactive':False,'prompt_token_ids':[4],'prompt_token_count':1,
            'replay_token_ids':[],'tokenizer':{'vocab_size':260},'tensor_data_byte_order':'little','adapter_files':[],
            'source_files':[{'path':str(self.source),'stat':source_stat(self.source),'size_bytes':self.source.stat().st_size}],
            'logits_file':path.name+'.logits.bin','eos_token_id':2,'eot_token_id':-1}
        frame={'event':'logits','phase':'prefill','input_position':0,'input_token_id':4,'offset_bytes':0,'vocab_size':260}
        path.write_text(''.join(json.dumps(e)+'\n' for e in [run,*records,frame,{'event':'summary','status':'completed'}]))
        Path(str(path)+'.data.bin').write_bytes(payload);z=[0.]*260;z[2]=h[0]
        Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f',*z));return path

    def plan(self,**kwargs):
        return plan_last_ffn([str(self.edit)],[str(self.preserve)],self.root/'plan.json',self.allowed,**kwargs)

    def test_internal_response_and_protected_prefix_with_active_branches(self):
        r=self.plan();p=json.loads(Path(r['recording_file']).read_text())
        self.assertFalse(r['healthy_reference_used']);self.assertFalse(r['training_applied'])
        self.assertGreaterEqual(p['predictions'][0]['nominal_gap_before_RMS'],1)
        self.assertLess(p['predictions'][1]['protected_logit_max_abs'],.001)
        exported=export_last_ffn(r['recording_file'],self.root/'new.gguf',self.allowed)
        a=self.source.read_bytes();b=Path(exported['file']).read_bytes();t=self.tensors['blk.0.ffn_down.weight'];start=t['file_offset'];end=start+t['nbytes']
        self.assertNotEqual(a[start:end],b[start:end]);self.assertEqual(a[:start],b[:start]);self.assertEqual(a[end:],b[end:])

    def test_graph_dependency_tampering_rejected(self):
        rows=[json.loads(s) for s in self.edit.read_text().splitlines()]
        next(e for e in rows if e.get('name')=='ffn_out-0')['sources'][1]['tensor_id']=999
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in rows))
        with self.assertRaisesRegex(ValueError,'dependency'):self.plan()

    def test_nominal_reconstruction_and_partial_payload_rejected(self):
        data=Path(str(self.edit)+'.data.bin');raw=data.read_bytes();data.write_bytes(struct.pack('<f',99)+raw[4:])
        with self.assertRaisesRegex(ValueError,'reconstruction'):self.plan()
        data.write_bytes(raw)
        rows=[json.loads(s) for s in self.edit.read_text().splitlines()]
        next(e for e in rows if e.get('name')=='ffn_swiglu-0')['capture_partial']=True
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in rows))
        with self.assertRaisesRegex(ValueError,'Complete'):self.plan()

    def test_conflicting_constraints_and_delta_bound_rejected(self):
        with self.assertRaisesRegex(ValueError,'Incompatible'):
            plan_last_ffn([str(self.edit)],[str(self.edit)],self.root/'bad.json',self.allowed)
        with self.assertRaisesRegex(ValueError,'L2 bound'):self.plan(max_delta_l2=.001)

    def test_tampered_plan_overwrite_and_existing_output_rejected(self):
        r=self.plan();p=Path(r['recording_file']);original=p.read_text();a=json.loads(original);a['factors'][0]['boost']+=1;p.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'recomputed'):export_last_ffn(p,self.root/'bad.gguf',self.allowed)
        p.write_text(original)
        with self.assertRaisesRegex(ValueError,'source overwrite'):export_last_ffn(p,self.source,self.allowed)
        target=self.root/'existing.gguf';target.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):export_last_ffn(p,target,self.allowed)
        self.assertEqual(target.read_bytes(),b'keep')

    def test_compact_trace_rejected(self):
        rows=[json.loads(s) for s in self.edit.read_text().splitlines()];rows[0]['compact_path_execution']={'enabled':True}
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in rows))
        with self.assertRaises(ValueError):self.plan()

    def replayed_trace(self,label,x,count):
        path=self.trace(label,x);rows=[json.loads(s) for s in path.read_text().splitlines()]
        run=rows[0];run['replay_token_ids']=[4]*(count-1)
        tensor_rows=[e for e in rows if e['event']=='tensor'];frame=next(e for e in rows if e['event']=='logits')
        data=Path(str(path)+'.data.bin').read_bytes();logits=Path(str(path)+'.logits.bin').read_bytes();expanded=[run]
        for step in range(count):
            for row in tensor_rows:
                e=dict(row);e.update(phase='prefill' if step==0 else 'decode',token_position_start=step,
                    token_position_end_exclusive=step+1,data_offset_bytes=row['data_offset_bytes']+step*len(data));expanded.append(e)
            e=dict(frame);e.update(phase='prefill' if step==0 else 'decode',input_position=step,offset_bytes=step*len(logits));expanded.append(e)
        expanded.append(rows[-1]);path.write_text(''.join(json.dumps(e)+'\n' for e in expanded))
        Path(str(path)+'.data.bin').write_bytes(data*count);Path(str(path)+'.logits.bin').write_bytes(logits*count)
        return path

    def test_protects_every_decode_state_beyond_sixteen_joint_points(self):
        controls=[self.replayed_trace('control'+str(i),[0,1]+[0]*62,12) for i in range(3)]
        p=plan_last_ffn([str(self.edit)],[str(p) for p in controls],self.root/'long-plan.json',self.allowed)
        full=json.loads(Path(p['recording_file']).read_text())
        self.assertEqual(p['prediction_points'],37)
        self.assertEqual(full['factors'][0]['geometry']['joint_constraint_count'],37)
        protected=[p for p in full['predictions'] if p['role']=='preserve']
        self.assertEqual(len(protected),36)
        self.assertTrue(all(p['protected_logit_max_abs']<.001 for p in protected))
        export_last_ffn(p['recording_file'],self.root/'long.gguf',self.allowed)

    def test_rejects_conflicting_late_decode_constraint(self):
        # First protected hidden input is independent; only the decode hidden
        # input conflicts with the edit. Neither first-frame-only protection
        # nor silently ignoring later constraints may accept this trajectory.
        path=self.replayed_trace('late-conflict',[0,1]+[0]*62,2)
        rows=[json.loads(s) for s in path.read_text().splitlines()];data=bytearray(Path(str(path)+'.data.bin').read_bytes())
        replacements={'ffn_swiglu-0':[1]+[0]*63,'ffn_out-0':[.25]+[0]*31,'l_out-0':[-.75]+[0]*31,
            'result_norm':[-.75/math.sqrt(.75**2/32+1e-5)]+[0]*31}
        for e in rows:
            if e.get('event')=='tensor' and e['phase']=='decode' and e['name'] in replacements:
                struct.pack_into('<'+str(len(replacements[e['name']]))+'f',data,e['data_offset_bytes'],*replacements[e['name']])
        Path(str(path)+'.data.bin').write_bytes(data);z=bytearray(Path(str(path)+'.logits.bin').read_bytes())
        struct.pack_into('<f',z,260*4+2*4,replacements['result_norm'][0]);Path(str(path)+'.logits.bin').write_bytes(z)
        with self.assertRaisesRegex(ValueError,'Incompatible'):
            plan_last_ffn([str(self.edit)],[str(path)],self.root/'bad-late.json',self.allowed)

    def test_total_trajectory_budget_is_still_bounded(self):
        path=self.replayed_trace('long-control',[0,1]+[0]*62,16)
        with self.assertRaisesRegex(ValueError,'64 total'):
            plan_last_ffn([str(self.edit)],[str(path)]*4,self.root/'too-many.json',self.allowed)

    def test_actual_mcp_plan_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root)],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    p=await session.call_tool('model_plan_last_ffn_response',{'edit_trace_files':[str(self.edit)],'preserve_trace_files':[str(self.preserve)]})
                    self.assertFalse(p.isError,p.content)
                    e=await session.call_tool('model_export_last_ffn_response',{'recording_file':p.structuredContent['recording_file']})
                    self.assertFalse(e.isError,e.content);self.assertTrue(e.structuredContent['all_other_file_bytes_identical'])
        asyncio.run(run())
