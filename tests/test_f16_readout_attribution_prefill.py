import asyncio,json,os,subprocess,sys,unittest
from pathlib import Path
from copy import deepcopy
import test_f16_readout_attribution as fixtures
from gguf_debugger import output_inverse, f16_readout_attribution as strict
from gguf_debugger.f16_readout_attribution_prefill import explain_f16_output_row_change as explain


class PrefillAttributionTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.F16ReadoutAttributionTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        for path in (self.f.before,self.f.after):self.extend(path)

    def extend(self,path):
        events=[json.loads(v) for v in path.read_text().splitlines()];run,tensor,logit,summary=events
        run.update(prompt_token_ids=[4]*76,prompt_token_count=76,batch_size=64)
        tensor['token_position_end_exclusive']=76;tensor['data_offset_bytes']=128
        extra=deepcopy(tensor);extra['token_position_end_exclusive']=64;extra['data_offset_bytes']=0
        logit['input_position']=75
        path.write_text(''.join(json.dumps(v)+'\n' for v in (run,extra,tensor,logit,summary)))
        data=Path(str(path)+'.data.bin');data.write_bytes(data.read_bytes()*2)

    def call(self):
        return explain(self.f.before,self.f.after,0,3,0,self.f.allowed)

    def test_valid_extra_prefill_boundary_and_original_globals_unchanged(self):
        self.assertIs(strict._snapshot,output_inverse._snapshot)
        r=self.call();self.assertEqual(r['all_cells_signed_sum'],1.25);self.assertEqual(r['snapshot_profile'],'native_prefill_batch_boundaries_v1')
        with self.assertRaises(ValueError):strict.explain_f16_output_row_change(self.f.before,self.f.after,0,3,0,self.f.allowed)
        self.assertIs(strict._snapshot,output_inverse._snapshot)

    def test_arbitrary_extra_norm_or_missing_prediction_state_rejected(self):
        path=self.f.after;original=path.read_text()
        for change in ('nonboundary','decode','missing_final'):
            events=[json.loads(v) for v in original.splitlines()]
            if change=='nonboundary':events[1]['token_position_end_exclusive']=63
            elif change=='decode':events[1]['phase']='decode'
            else:events.pop(2)
            path.write_text(''.join(json.dumps(v)+'\n' for v in events))
            with self.assertRaises(ValueError):self.call()

    def test_false_batch_or_prompt_count_rejected(self):
        path=self.f.after;original=path.read_text()
        for key,value in [('batch_size',0),('batch_size',True),('prompt_token_count',77)]:
            events=[json.loads(v) for v in original.splitlines()];events[0][key]=value
            path.write_text(''.join(json.dumps(v)+'\n' for v in events))
            with self.assertRaises(ValueError):self.call()

    @unittest.skipUnless(os.environ.get('GGUF_DEBUG_NATIVE'),'Native tracer configured')
    def test_actual_native_long_prefill_has_extra_norm_and_is_accepted(self):
        from experiments.audit_python_mixed import trace
        paths=[]
        for label,model in [('native-before',self.f.before_model),('native-after',self.f.after_model)]:
            path=self.f.root/(label+'.jsonl');paths.append(path)
            subprocess.run([os.environ['GGUF_DEBUG_NATIVE'],'--model',str(model),'--prompt','Hi '*30,'--output',str(path),'--ctx-size','128','--threads','2','--n-predict','0','--gpu-layers','0',
                '--save-logits','--save-tensor-data','--filter','result_norm','--no-replay-compare'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,timeout=30)
        ev,frames,_=trace(str(paths[0]));self.assertGreater(ev[0]['prompt_token_count'],64)
        self.assertGreater(sum(e.get('name')=='result_norm' for e in ev),len(frames))
        r=explain(*paths,0,3,0,self.f.allowed);self.assertGreater(r['native_row_logit_change'],1.)

    def test_actual_MCP_profile_handles_chunked_recording(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def request():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.f16_readout_attribution_prefill','--root',str(self.f.root),'--work',str(self.f.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize()
                    r=await s.call_tool('model_explain_f16_output_row_change',{'before_trace_file':str(self.f.before),'after_trace_file':str(self.f.after),'frame_index':0,'row_id':3,'contrast_token_id':0})
                    self.assertFalse(r.isError,r.content);self.assertEqual(r.structuredContent['all_cells_signed_sum'],1.25)
                    saved=json.loads(Path(r.structuredContent['report_file']).read_text());self.assertEqual(saved['snapshot_profile'],'native_prefill_batch_boundaries_v1')
        asyncio.run(request())
