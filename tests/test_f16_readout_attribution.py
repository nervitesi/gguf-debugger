import asyncio,json,math,os,struct,subprocess,sys,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from fixture_gguf import _tiny_llama,make_gguf
from gguf_debugger.f16_readout_attribution import explain_f16_output_row_change
from gguf_debugger.provenance import source_stat
from gguf_debugger.last_ffn import sha


class F16ReadoutAttributionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        tensors,self.metadata=_tiny_llama()
        tensors=[replace(t,payload=struct.pack('<8320f',*(([1.]+[0.]*31)*260))) if t.name=='token_embd.weight' else t for t in tensors]
        self.base=tensors;self.old=[.5,-.5]+[0.]*30;self.new=[1.5,-.75,.25]+[0.]*29
        self.before_model=self.model('before.gguf',self.old);self.after_model=self.model('after.gguf',self.new)
        self.h=[1.,2.,3.]+[0.]*29
        self.before=self.record('before',self.before_model,self.old,self.h);self.after=self.record('after',self.after_model,self.new,self.h)

    def model(self,name,row,other=False):
        values=[0.]*(32*260);values[3*32:4*32]=row
        tensors=[replace(t,kind=1,payload=struct.pack('<8320e',*values)) if t.name=='output.weight' else t for t in self.base]
        if other:tensors=[replace(t,payload=bytes([1])+t.payload[1:]) if t.name=='blk.0.ffn_down.weight' else t for t in tensors]
        return make_gguf(tensors,self.metadata).write(self.root/name)

    def record(self,name,model,row,h):
        path=self.root/(name+'.jsonl')
        run={'event':'run','run_id':name,'n_predict':0,'interactive':False,'prompt_token_ids':[4],'prompt_token_count':1,'replay_token_ids':[],
            'tensor_data_byte_order':'little','tokenizer':{'vocab_size':260},'source_files':[{'path':str(model),'stat':source_stat(model),'size_bytes':model.stat().st_size}],
            'logits_file':path.name+'.logits.bin','adapter_files':[]}
        tensor={'event':'tensor','run_id':name,'name':'result_norm','phase':'prefill','token_position_end_exclusive':1,'dtype':'f32','shape':[32,1,1,1],
            'capture_partial':False,'captured_bytes':128,'capture_layout':'ggml_logical_axis_0_fastest','data_offset_bytes':0,'data_file':path.name+'.data.bin'}
        logits={'event':'logits','phase':'prefill','input_token_id':4,'input_position':0,'offset_bytes':0,'vocab_size':260}
        path.write_text(''.join(json.dumps(v)+'\n' for v in (run,tensor,logits,{'event':'summary','status':'completed'})))
        Path(str(path)+'.data.bin').write_bytes(struct.pack('<32f',*h))
        z=[0.]*260;z[3]=math.fsum(a*b for a,b in zip(h,row));Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f',*z));return path

    def allowed(self,file):
        path=Path(file).resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(self.root):raise ValueError('Outside configured root')
        return path

    def explain(self,**kw):
        return explain_f16_output_row_change(self.before,self.after,0,3,0,self.allowed,**kw)

    def test_real_stored_cells_offsets_and_signed_conservation(self):
        out=self.root/'report.json';r=self.explain(top_k=2,output=out)
        self.assertEqual(r['all_cells_signed_sum'],1.25);self.assertEqual(r['all_positive_sum'],1.75);self.assertEqual(r['all_negative_sum'],-.5)
        self.assertEqual(r['top_signed_sum']+r['unlisted_signed_sum'],1.25)
        self.assertEqual([v['cell'] for v in r['top_cells']],[0,2]);self.assertEqual(r['changed_cells'],3)
        for c in r['top_cells']:
            with self.after_model.open('rb') as f:f.seek(c['after_file_offset']);self.assertEqual(struct.unpack('<e',f.read(2))[0],c['after_weight'])
        self.assertFalse(r['safe_individual_cell_edit_proven']);self.assertEqual(json.loads(out.read_text())['all_cells_signed_sum'],1.25)

    def test_reverse_orientation_and_identical_model_sham(self):
        r=explain_f16_output_row_change(self.after,self.before,0,3,0,self.allowed);self.assertEqual(r['all_cells_signed_sum'],-1.25)
        s=explain_f16_output_row_change(self.before,self.before,0,3,0,self.allowed);self.assertEqual(s['all_cells_signed_sum'],0.)
        self.assertEqual(s['top_cells'],[]);self.assertEqual(s['changed_cells'],0)

    def test_changed_state_and_nonselected_logits_rejected(self):
        wrong=self.record('wrong',self.after_model,self.new,[2.,2.,3.]+[0.]*29)
        with self.assertRaises(ValueError):explain_f16_output_row_change(self.before,wrong,0,3,0,self.allowed)
        z=Path(str(self.after)+'.logits.bin');raw=bytearray(z.read_bytes());raw[0:4]=struct.pack('<f',.01);z.write_bytes(raw)
        with self.assertRaises(ValueError):self.explain()

    def test_signed_zero_nonrow_difference_rejected(self):
        p=Path(str(self.after)+'.logits.bin');raw=bytearray(p.read_bytes());raw[:4]=struct.pack('<f',-0.);p.write_bytes(raw)
        with self.assertRaises(ValueError):self.explain()

    def test_unowned_weight_change_rejected_even_with_matching_head(self):
        model=self.model('unowned.gguf',self.new,other=True);rec=self.record('unowned',model,self.new,self.h)
        with self.assertRaises(ValueError):explain_f16_output_row_change(self.before,rec,0,3,0,self.allowed)

    def test_partial_or_stale_snapshot_rejected(self):
        events=[json.loads(v) for v in self.after.read_text().splitlines()];events[1]['capture_partial']=True
        self.after.write_text(''.join(json.dumps(v)+'\n' for v in events))
        with self.assertRaises(ValueError):self.explain()
        self.after=self.record('after',self.after_model,self.new,self.h)
        with self.after_model.open('r+b') as f:f.seek(-1,2);f.write(b'\1')
        with self.assertRaises(ValueError):self.explain()

    def test_bounds_and_existing_report_rejected(self):
        for args in [(True,3,0),(16,3,0),(0,260,0),(0,3,3)]:
            with self.assertRaises(ValueError):explain_f16_output_row_change(self.before,self.after,*args,self.allowed)
        out=self.root/'report.json';self.explain(output=out)
        with self.assertRaises(FileExistsError):self.explain(output=out)

    def test_late_sidecar_mutation_prevents_publication(self):
        out=self.root/'report.json'
        def mutate():
            with Path(str(self.after)+'.data.bin').open('r+b') as f:f.write(struct.pack('<f',5.))
        with self.assertRaises(ValueError):self.explain(output=out,pre_publish=mutate)
        self.assertFalse(out.exists())

    def test_native_logit_reconstruction_error_rejected(self):
        p=Path(str(self.after)+'.logits.bin');raw=bytearray(p.read_bytes());raw[12:16]=struct.pack('<f',9.);p.write_bytes(raw)
        with self.assertRaises(ValueError):self.explain()

    @unittest.skipUnless(os.environ.get('GGUF_DEBUG_NATIVE'),'Native tracer configured')
    def test_actual_native_matched_state_readout_contributions(self):
        paths=[]
        for name,model in [('native-before',self.before_model),('native-after',self.after_model)]:
            path=self.root/(name+'.jsonl');paths.append(path)
            subprocess.run([os.environ['GGUF_DEBUG_NATIVE'],'--model',str(model),'--prompt','Hi','--output',str(path),'--ctx-size','128','--threads','2','--n-predict','0','--gpu-layers','0',
                '--save-logits','--save-tensor-data','--filter','result_norm','--no-replay-compare'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,timeout=30)
        r=explain_f16_output_row_change(*paths,0,3,0,self.allowed)
        self.assertGreater(r['native_row_logit_change'],1.);self.assertLess(max(r['stored_row_reconstruction_errors']),.001)

    def test_actual_MCP_repeat_creates_reports_without_mutating_inputs(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        before_sha=sha(self.before_model);after_stamp=source_stat(self.after_model)
        async def request():
            args={'before_trace_file':str(self.before),'after_trace_file':str(self.after),'frame_index':0,'row_id':3,'contrast_token_id':0,'top_k':2}
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.f16_readout_attribution','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();self.assertEqual({t.name for t in (await s.list_tools()).tools},{'model_explain_f16_output_row_change'})
                    a=await s.call_tool('model_explain_f16_output_row_change',args);b=await s.call_tool('model_explain_f16_output_row_change',args)
                    self.assertFalse(a.isError);self.assertFalse(b.isError);x=a.structuredContent;y=b.structuredContent
                    self.assertNotEqual(x.pop('report_file'),y.pop('report_file'));self.assertEqual(x,y)
                    bad=await s.call_tool('model_explain_f16_output_row_change',{**args,'before_trace_file':sys.executable});self.assertTrue(bad.isError)
        asyncio.run(request());self.assertEqual(sha(self.before_model),before_sha);self.assertEqual(source_stat(self.after_model),after_stamp)
