import asyncio,json,os,struct,subprocess,sys,unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import test_f16_readout_attribution as fixtures
from fixture_gguf import make_gguf
from gguf_debugger.f16_readout_gap import explain_f16_output_gap_change as explain
from gguf_debugger.last_ffn import sha

class MultirowGapTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.F16ReadoutAttributionTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.root=self.f.root
        values=[0.]*(260*32);values[96:128]=self.f.new;values[160]=.25
        tensors=[replace(t,kind=1,payload=struct.pack('<8320e',*values)) if t.name=='output.weight' else t for t in self.f.base]
        self.new=make_gguf(tensors,self.f.metadata).write(self.root/'multi.gguf')
        self.after=self.f.record('multi',self.new,self.f.new,self.f.h)
        path=Path(str(self.after)+'.logits.bin');raw=bytearray(path.read_bytes());raw[20:24]=struct.pack('<f',.25);path.write_bytes(raw)
    def call(self,**kwargs):
        return explain(self.f.before,self.after,0,[3,5],3,5,self.f.allowed,**kwargs)
    def test_joint_gap_accounts_for_both_rows_and_negative_cancellation(self):
        r=self.call(top_k=1)
        self.assertEqual(r['stored_gap_change'],1.)
        self.assertEqual(r['native_gap_change'],1.)
        self.assertEqual(r['positive_sum'],1.5);self.assertEqual(r['negative_sum'],-.5)
        self.assertEqual(r['top_signed_sum']+r['unlisted_signed_sum'],1.)
        self.assertEqual({x['row_id'] for x in r['rows']},{3,5})
        self.assertFalse(r['safe_individual_cell_edit_proven'])
        for c in r['top_cells']:
            with self.new.open('rb') as f:f.seek(c['b_file_offset']);self.assertEqual(struct.unpack('<e',f.read(2))[0],c['b_after_weight'])
    def test_omitted_edited_row_and_nonrow_model_change_rejected(self):
        with self.assertRaises(ValueError):explain(self.f.before,self.after,0,[3],3,5,self.f.allowed)
        bad=self.f.model('unowned.gguf',self.f.new,other=True);rec=self.f.record('unowned',bad,self.f.new,self.f.h)
        with self.assertRaises(ValueError):explain(self.f.before,rec,0,[3,5],3,5,self.f.allowed)
    def test_reverse_and_unedited_contrast_and_sham(self):
        self.assertEqual(explain(self.after,self.f.before,0,[3,5],3,5,self.f.allowed)['stored_gap_change'],-1.)
        self.assertEqual(explain(self.f.before,self.after,0,[3,5],3,0,self.f.allowed)['stored_gap_change'],1.25)
        self.assertEqual(explain(self.f.before,self.f.before,0,[3,5],3,5,self.f.allowed)['top_cells'],[])
    def test_changed_state_partial_or_unselected_signed_zero_rejected(self):
        p=Path(str(self.after)+'.data.bin');raw=p.read_bytes();p.write_bytes(struct.pack('<f',2.)+raw[4:])
        with self.assertRaises(ValueError):self.call()
        p.write_bytes(raw)
        z=Path(str(self.after)+'.logits.bin');raw=z.read_bytes();z.write_bytes(struct.pack('<f',-0.)+raw[4:])
        with self.assertRaises(ValueError):self.call()
        z.write_bytes(raw)
        ev=[json.loads(v) for v in self.after.read_text().splitlines()];ev[1]['capture_partial']=True
        self.after.write_text(''.join(json.dumps(v)+'\n' for v in ev))
        with self.assertRaises(ValueError):self.call()
    def extend(self,path,n=29):
        run,tensor,logit,summary=[json.loads(v) for v in path.read_text().splitlines()]
        run['replay_token_ids']=[4]*(n-1);events=[run]
        for i in range(n):
            t=deepcopy(tensor);l=deepcopy(logit)
            t.update(phase='prefill' if i==0 else 'decode',token_position_end_exclusive=i+1,data_offset_bytes=i*128)
            l.update(phase=t['phase'],input_position=i,offset_bytes=i*260*4)
            events.extend([t,l])
        path.write_text(''.join(json.dumps(v)+'\n' for v in events+[summary]))
        for ext in ('.data.bin','.logits.bin'):
            p=Path(str(path)+ext);p.write_bytes(p.read_bytes()*n)
    def test_later_decode_frame_and_64_frame_cap(self):
        for p in (self.f.before,self.after):self.extend(p)
        r=explain(self.f.before,self.after,28,[3,5],3,5,self.f.allowed)
        self.assertEqual(r['stored_gap_change'],1.)
        with self.assertRaises(ValueError):explain(self.f.before,self.after,29,[3,5],3,5,self.f.allowed)
        with self.assertRaises(ValueError):explain(self.f.before,self.after,64,[3,5],3,5,self.f.allowed)
    def test_bad_ids_bounds_and_native_reconstruction_rejected(self):
        for rows,a,b,k in [([3,3],3,5,24),([],3,5,24),([True],3,5,24),([3,5],3,3,24),([3,5],260,5,24),([3,5],3,5,True)]:
            with self.assertRaises(ValueError):explain(self.f.before,self.after,0,rows,a,b,self.f.allowed,top_k=k)
        path=Path(str(self.after)+'.logits.bin');raw=bytearray(path.read_bytes());raw[12:16]=struct.pack('<f',9.);path.write_bytes(raw)
        with self.assertRaises(ValueError):self.call()
    def test_late_sidecar_change_and_existing_report_rejected(self):
        out=self.root/'report.json';self.call(output=out)
        with self.assertRaises(FileExistsError):self.call(output=out)
        def mutate():
            p=Path(str(self.after)+'.data.bin');p.write_bytes(struct.pack('<f',9.)+p.read_bytes()[4:])
        target=self.root/'stale.json'
        with self.assertRaises(ValueError):self.call(output=target,pre_publish=mutate)
        self.assertFalse(target.exists())
    @unittest.skipUnless(os.environ.get('GGUF_DEBUG_NATIVE'),'Native tracer configured')
    def test_actual_native_both_modified_rows_reconstruct(self):
        paths=[]
        for name,model in [('native-base',self.f.before_model),('native-multi',self.new)]:
            path=self.root/(name+'.jsonl');paths.append(path)
            subprocess.run([os.environ['GGUF_DEBUG_NATIVE'],'--model',str(model),'--prompt','Hi','--output',str(path),'--ctx-size','128','--threads','2','--n-predict','0','--gpu-layers','0','--save-logits','--save-tensor-data','--filter','result_norm','--no-replay-compare'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,timeout=30)
        r=explain(*paths,0,[3,5],3,5,self.f.allowed)
        self.assertLess(abs(r['native_minus_stored_change']),.002)
    def test_actual_MCP_root_guard_and_repeat_determinism(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.f16_readout_gap','--root',str(self.root),'--work',str(self.root/'reports')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize()
                    self.assertEqual([t.name for t in (await s.list_tools()).tools],['model_explain_f16_output_gap_change'])
                    args={'before_trace_file':str(self.f.before),'after_trace_file':str(self.after),'frame_index':0,'edited_row_ids':[3,5],'token_a':3,'token_b':5,'top_k':2}
                    x=await s.call_tool('model_explain_f16_output_gap_change',args);y=await s.call_tool('model_explain_f16_output_gap_change',args)
                    self.assertFalse(x.isError);self.assertFalse(y.isError)
                    a=x.structuredContent;b=y.structuredContent;self.assertNotEqual(a.pop('report_file'),b.pop('report_file'));self.assertEqual(a,b)
                    bad=await s.call_tool('model_explain_f16_output_gap_change',{**args,'before_trace_file':sys.executable});self.assertTrue(bad.isError)
        old=sha(self.new);asyncio.run(run());self.assertEqual(sha(self.new),old)
