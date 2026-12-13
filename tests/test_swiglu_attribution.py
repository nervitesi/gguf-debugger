"""Independent typed-GGUF and scalar graph fixtures for three-matrix attribution."""
import asyncio,json,math,os,struct,sys,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from unittest import mock
from fixture_gguf import _tiny_llama,make_gguf
from gguf_debugger.reader import GGUF
from gguf_debugger.provenance import source_stat
from gguf_debugger.last_ffn import sha
import gguf_debugger.swiglu_attribution as module


def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]


class SwiGLUAttributionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name).resolve()
        self.before=self.model('before',False);self.after=self.model('after',True)
        self.a=self.capture(self.before,'a');self.b=self.capture(self.after,'b')

    def allowed(self,path):
        p=Path(path).resolve(strict=True)
        if not p.is_file() or not p.is_relative_to(self.root):raise ValueError('Outside configured roots')
        return p

    def model(self,label,after):
        tensors,meta=_tiny_llama();out=[]
        for t in tensors:
            if t.name in ('blk.0.ffn_gate.weight','blk.0.ffn_up.weight'):
                values=[0.]*2048;values[0]=(-.25 if after else -.125) if '.ffn_gate.' in t.name else (-.375 if after else -.25)
                values[33]=.25 if '.ffn_gate.' in t.name else (.25 if after else .125)
                values[64]=.125 if '.ffn_gate.' in t.name else -.125
                kind=0 if after else 1;t=replace(t,kind=kind,payload=struct.pack('<2048'+('f' if kind==0 else 'e'),*values))
            if t.name=='blk.0.ffn_down.weight':
                values=[0.]*2048;values[0]=2. if after else .25;values[1]=-.5 if after else .125;values[64]=.125
                t=replace(t,kind=0,payload=struct.pack('<2048f',*values))
            if t.name=='output.weight':
                values=[0.]*8320;values[2*32]=1;t=replace(t,payload=struct.pack('<8320f',*values))
            out.append(t)
        return make_gguf(out,meta).write(self.root/(label+'.gguf'))

    def capture(self,model,label,residual=None):
        path=self.root/(label+'.jsonl');residual=residual or [-1.,.5]+[0.]*30
        with GGUF(model) as m:
            parts={k:m.tensor('blk.0.ffn_'+k+'.weight') for k in ('gate','up','down')};head=m.tensor('output.weight')
        def read(t):
            with model.open('rb') as f:f.seek(t['file_offset']);raw=f.read(t['nbytes'])
            return struct.unpack('<'+str(t['n_elements'])+('e' if t['type']=='F16' else 'f'),raw)
        g,u,d=[read(parts[k]) for k in ('gate','up','down')];readout=read(head)
        h=[f32(v/math.sqrt(math.fsum(x*x for x in residual)/32+1e-5)) for v in residual]
        gv=[f32(math.fsum(g[j*32+i]*h[i] for i in range(32))) for j in range(64)]
        uv=[f32(math.fsum(u[j*32+i]*h[i] for i in range(32))) for j in range(64)]
        x=[f32(a/(1+math.exp(-a))*b) for a,b in zip(gv,uv)]
        down=[f32(math.fsum(d[i*64+j]*x[j] for j in range(64))) for i in range(32)];y=[f32(a+b) for a,b in zip(residual,down)]
        final=[f32(v/math.sqrt(math.fsum(a*a for a in y)/32+1e-5)) for v in y]
        def src(name,index,identity):return {'name':name,'source_index':index,'tensor_id':identity}
        specs=[('ffn_inp-0','ADD',residual,1,[]),('ffn_norm-0','MUL',h,2,[]),
          ('ffn_gate-0','MUL_MAT',gv,3,[src(parts['gate']['name'],0,90),src('ffn_norm-0',1,2)]),
          ('ffn_up-0','MUL_MAT',uv,4,[src(parts['up']['name'],0,91),src('ffn_norm-0',1,2)]),
          ('ffn_swiglu-0','GLU',x,5,[src('ffn_gate-0',0,3),src('ffn_up-0',1,4)]),
          ('ffn_out-0','MUL_MAT',down,6,[src(parts['down']['name'],0,92),src('ffn_swiglu-0',1,5)]),
          ('l_out-0','ADD',y,7,[src('ffn_out-0',0,6),src('ffn_inp-0',1,1)]),('result_norm','MUL',final,8,[])]
        payload=bytearray();events=[]
        for name,op,values,identity,sources in specs:
            raw=struct.pack('<'+str(len(values))+'f',*values)
            events.append({'event':'tensor','run_id':label,'name':name,'op':op,'shape':[len(values),1,1,1],'tensor_id':identity,'sources':sources,
                'phase':'prefill','token_position_start':0,'token_position_end_exclusive':1,'dtype':'f32','capture_partial':False,
                'capture_layout':'ggml_logical_axis_0_fastest','captured_bytes':len(raw),'total_elements':len(values),'data_file':path.name+'.data.bin','data_offset_bytes':len(payload)})
            payload+=raw
        run={'event':'run','run_id':label,'n_predict':0,'interactive':False,'prompt_token_ids':[4],'prompt_token_count':1,'replay_token_ids':[],
             'tokenizer':{'vocab_size':260},'tensor_data_byte_order':'little','adapter_files':[],'source_files':[{'path':str(model),'stat':source_stat(model),'size_bytes':model.stat().st_size}],
             'logits_file':path.name+'.logits.bin','eos_token_id':2,'eot_token_id':-1}
        frame={'event':'logits','phase':'prefill','input_position':0,'input_token_id':4,'offset_bytes':0,'vocab_size':260}
        path.write_text(''.join(json.dumps(e)+'\n' for e in [run,*events,frame,{'event':'summary','status':'completed'}]));Path(str(path)+'.data.bin').write_bytes(payload)
        logits=[f32(math.fsum(readout[j*32+i]*final[i] for i in range(32))) for j in range(260)];Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f',*logits))
        return path

    def call(self,**kwargs):
        params={'before_trace_file':str(self.a),'after_trace_file':str(self.b),'frame_index':0,'token_a':0,'token_b':2,'allowed':self.allowed}
        return module.explain_swiglu_change(**(params|kwargs))

    def test_typed_gate_up_down_contributions_and_cells_conserve_native_gap(self):
        before={p:sha(p) for p in (self.before,self.after)};r=self.call(output=self.root/'report.json',top_k=1)
        self.assertGreater(r['changed_stored_numeric_coefficients']['gate'],0);self.assertGreater(r['changed_stored_numeric_coefficients']['up'],0)
        self.assertLess(r['signed_conservation_error'],1e-10);self.assertLess(r['scaled_conservation_error'],1e-10)
        self.assertAlmostEqual(r['FFN_effect_at_before_RMS_scale']+r['joint_RMS_effect'],r['nominal_scaled_gap_change'],places=10)
        self.assertAlmostEqual(r['top_neurons_sum']+r['unlisted_neurons_sum'],r['total_pre_RMS_gap_change'],places=10)
        self.assertLess(r['unlisted_neurons_sum'],0)
        n=r['top_absolute_neurons'][0];self.assertEqual(n['neuron'],0)
        self.assertAlmostEqual(n['down_weight_effect_at_before_activation']+n['measured_activation_effect_at_after_down'],n['pre_RMS_gap_contribution'])
        with GGUF(self.before) as m:t=m.tensor('blk.0.ffn_gate.weight')
        self.assertEqual(n['gate']['strongest_changed_input_terms'][0]['before_byte_offset'],t['file_offset'])
        self.assertTrue(r['native_before_after_execution_verified']);self.assertFalse(r['individual_neuron_intervention_verified']);self.assertFalse(r['new_weight_plan']);self.assertFalse(r['new_native_execution'])
        self.assertEqual(before,{p:sha(p) for p in before})

    def test_orientation_and_identical_model(self):
        r=self.call();s=self.call(token_a=2,token_b=0)
        self.assertAlmostEqual(s['total_pre_RMS_gap_change'],-r['total_pre_RMS_gap_change'])
        same=self.call(after_trace_file=str(self.a));self.assertEqual(same['top_absolute_neurons'],[]);self.assertEqual(same['native_scaled_gap_change'],0)

    def test_old_down_only_contract_rejects_gate_up_change(self):
        from gguf_debugger.ffn_matrix_attribution import compare_ffn_matrices
        with self.assertRaisesRegex(ValueError,'non-down'):compare_ffn_matrices(str(self.before),str(self.after),str(self.a),0,0,2,self.allowed)

    def test_graph_and_native_gate_payload_tamper_rejected(self):
        events=[json.loads(s) for s in self.b.read_text().splitlines()];gate=next(e for e in events if e.get('name')=='ffn_gate-0')
        gate['sources'][1]['tensor_id']=999;self.b.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'dependency mismatch'):self.call()
        self.b=self.capture(self.after,'new');events=[json.loads(s) for s in self.b.read_text().splitlines()];gate=next(e for e in events if e.get('name')=='ffn_gate-0')
        with Path(str(self.b)+'.data.bin').open('r+b') as f:f.seek(gate['data_offset_bytes']);f.write(struct.pack('<f',10.))
        with self.assertRaisesRegex(ValueError,'reconstruction'):self.call()

    def test_different_native_input_or_missing_checkpoint_rejected(self):
        self.b=self.capture(self.after,'different',[-2.,.5]+[0.]*30)
        with self.assertRaisesRegex(ValueError,'incoming'):self.call()
        self.b=self.capture(self.after,'missing');events=[json.loads(s) for s in self.b.read_text().splitlines()];events=[e for e in events if e.get('name')!='ffn_up-0'];self.b.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'Missing'):self.call()

    def test_other_payload_change_and_unused_logit_rejected(self):
        with GGUF(self.after) as m:t=m.tensor('blk.0.attn_q.weight')
        with self.after.open('r+b') as f:f.seek(t['file_offset']);f.write(struct.pack('<f',1.))
        self.b=self.capture(self.after,'changed-other')
        with self.assertRaisesRegex(ValueError,'non-down'):self.call()
        self.after=self.model('valid-other',True);self.b=self.capture(self.after,'valid-other-trace')
        with Path(str(self.b)+'.logits.bin').open('r+b') as f:f.seek(259*4);f.write(struct.pack('<f',.25))
        with self.assertRaisesRegex(ValueError,'FULL'):self.call()

    def test_bounds_root_symlink_and_existing_report(self):
        for kw in ({'frame_index':True},{'frame_index':16},{'token_a':False},{'token_b':260},{'token_a':2},{'top_k':0}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):self.call(**kw)
        with self.assertRaises(ValueError):self.call(before_trace_file='/etc/passwd')
        out=self.root/'exists';out.write_text('keep')
        with self.assertRaises(FileExistsError):self.call(output=out)
        data=Path(str(self.b)+'.data.bin');copy=self.root/'sidecar';data.rename(copy);data.symlink_to(copy)
        with self.assertRaisesRegex(ValueError,'symlink'):self.call()

    def test_boolean_recorded_tokens_are_not_integer_ids(self):
        for path in (self.a,self.b):
            ev=[json.loads(s) for s in path.read_text().splitlines()];ev[0]['prompt_token_ids']=[False]
            next(e for e in ev if e.get('event')=='logits')['input_token_id']=False
            path.write_text(''.join(json.dumps(e)+'\n' for e in ev))
        with self.assertRaisesRegex(ValueError,'token IDs'):self.call()

    def test_late_sidecar_mutation_blocks_atomic_publication(self):
        publish=module._publish;out=self.root/'bad.json';data=Path(str(self.b)+'.data.bin');stamp=data.stat()
        def mutate(path,result,verify):
            raw=bytearray(data.read_bytes());raw[-1]^=1;data.write_bytes(raw);os.utime(data,ns=(stamp.st_atime_ns,stamp.st_mtime_ns));return publish(path,result,verify)
        with mock.patch.object(module,'_publish',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'changed'):self.call(output=out)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.*.tmp')))

    def test_real_MCP_tool_registered_and_runs_with_old_tool_present(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();listed={t.name for t in (await session.list_tools()).tools};self.assertIn('model_explain_swiglu_change',listed);self.assertIn('model_compare_ffn_matrices',listed)
                    r=await session.call_tool('model_explain_swiglu_change',{'before_trace_file':str(self.a),'after_trace_file':str(self.b),'frame_index':0,'token_a':0,'token_b':2,'top_k':2})
                    self.assertFalse(r.isError,r.content);self.assertTrue(Path(r.structuredContent['recording_file']).exists());self.assertTrue(r.structuredContent['native_before_after_execution_verified'])
        asyncio.run(run())


if __name__=='__main__':unittest.main()
