import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_llama
from gguf_debugger.provenance import source_stat
from gguf_debugger.divergence import locate_divergence


class DivergenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        self.reference_model=write_tiny_llama(self.root/'reference.gguf')
        self.candidate_model=write_tiny_llama(self.root/'candidate.gguf')
        self.reference=self.trace('reference',self.reference_model,True)
        self.candidate=self.trace('candidate',self.candidate_model,False)

    def trace(self,name,model,healthy):
        path=self.root/(name+'.jsonl')
        run={'event':'run','run_id':name,'n_predict':0,'interactive':False,'tracing_enabled':True,
             'prompt_token_ids':[4],'prompt_token_count':1,'replay_token_ids':[],
             'tensor_data_byte_order':'little','tokenizer':{'vocab_size':260},
             'source_files':[{'path':str(model),'size_bytes':model.stat().st_size,'stat':source_stat(model)}],
             'logits_file':path.name+'.logits.bin','adapter_files':[],'filters':['input','Vcur']}
        input_values=[1.]*64;output=[0.]*64
        if healthy:output[3]=2;output[32+3]=3
        def tensor(index,name,op,shape,tid,offset,sources):
            return {'event':'tensor','run_id':run['run_id'],'graph_epoch':1,'phase':'prefill','name':name,
                    'op':op,'dtype':'f32','shape':shape,'tensor_id':tid,'capture_partial':False,
                    'captured_bytes':256,'capture_layout':'ggml_logical_axis_0_fastest',
                    'data_file':path.name+'.data.bin','data_offset_bytes':offset,'sources':sources,'layer':0}
        input_tensor=tensor(0,'input','MUL',[32,2,1,1],1,0,[])
        sources=[{'source_index':0,'name':'blk.0.attn_v.weight','op':'NONE','dtype':'f32','shape':[32,32,1,1],'tensor_id':10},
                 {'source_index':1,'name':'input','op':'MUL','dtype':'f32','shape':[32,2,1,1],'tensor_id':1}]
        matrix=tensor(1,'Vcur-0','MUL_MAT',[32,2,1,1],2,256,sources)
        alias=tensor(2,'Vcur-0','RESHAPE',[4,8,2,1],3,512,[{'tensor_id':2,'name':'Vcur-0'}])
        logits={'event':'logits','phase':'prefill','input_position':0,'input_token_id':4,'offset_bytes':0,'vocab_size':260}
        events=[run,input_tensor,matrix,alias,logits,{'event':'summary','status':'completed'}]
        path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        Path(str(path)+'.data.bin').write_bytes(struct.pack('<64f',*input_values)+struct.pack('<64f',*output)*2)
        Path(str(path)+'.logits.bin').write_bytes(bytes(1040));return path

    def allowed(self,file):
        path=Path(file).resolve(strict=True)
        if not path.is_relative_to(self.root):raise ValueError('Outside roots')
        return path

    def compare(self,**kwargs):return locate_divergence(self.reference,self.candidate,self.allowed,**kwargs)

    def rewrite(self,path,change):
        e=[json.loads(line) for line in path.read_text().splitlines()];change(e)
        path.write_text(''.join(json.dumps(x)+'\n' for x in e))

    def test_first_matrix_rows_and_alias_identity(self):
        r=self.compare();self.assertEqual(r['matching_prefix_tensors'],1)
        first=r['first_divergence'];self.assertEqual(first['op'],'MUL_MAT')
        m=first['matrix_localization'];self.assertTrue(m['eligible_for_scalar_repair'])
        self.assertEqual(m['weight_tensor'],'blk.0.attn_v.weight')
        self.assertTrue(m['input_bitwise_equal'])
        self.assertEqual(m['changed_output_row_count'],1)
        self.assertEqual(m['rows'][0]['output_channel'],3)
        self.assertEqual(m['rows'][0]['changed_token_rows'],[0,1])
        self.assertEqual([t['reference_output'] for t in m['rows'][0]['token_values']],[2.,3.])
        self.assertEqual(r['reference_weight_payload_bytes_read'],0)

    def test_no_divergence_and_tolerance(self):
        r=locate_divergence(self.reference,self.reference,self.allowed)
        self.assertEqual(r['status'],'no_observed_divergence');self.assertIsNone(r['first_divergence'])
        with self.assertRaises(ValueError):self.compare(tolerance=.1)

    def test_changed_rows_are_ranked_and_bounded(self):
        p=Path(str(self.reference)+'.data.bin');raw=p.read_bytes();output=[0.]*64
        for i in range(5):output[i]=i+1
        p.write_bytes(raw[:256]+struct.pack('<64f',*output)*2)
        m=self.compare(max_rows=2)['first_divergence']['matrix_localization']
        self.assertEqual(m['changed_output_row_count'],5)
        self.assertEqual([r['output_channel'] for r in m['rows']],[4,3])
        self.assertTrue(m['rows_truncated'])

    def test_upstream_divergence_is_not_skipped(self):
        p=Path(str(self.candidate)+'.data.bin');raw=bytearray(p.read_bytes());struct.pack_into('<f',raw,0,2);p.write_bytes(raw)
        r=self.compare();self.assertEqual(r['first_divergence']['name'],'input')
        self.assertFalse(r['first_divergence']['matrix_localization']['eligible_for_scalar_repair'])

    def test_missing_input_does_not_claim_matrix_cause(self):
        for p in (self.reference,self.candidate):self.rewrite(p,lambda e:e.pop(1))
        r=self.compare();self.assertFalse(r['first_divergence']['matrix_localization']['eligible_for_scalar_repair'])
        self.assertIn('missing',r['first_divergence']['matrix_localization']['reason'])

    def test_partial_nonfinite_and_alignment_rejected(self):
        original=self.reference.read_text()
        self.rewrite(self.reference,lambda e:e[1].update(capture_partial=True))
        with self.assertRaises(ValueError):self.compare()
        self.reference.write_text(original)
        for p in (self.reference,self.candidate):
            side=Path(str(p)+'.data.bin');raw=bytearray(side.read_bytes());struct.pack_into('<f',raw,0,float('nan'));side.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):self.compare()

    def test_changed_source_and_runtime_mismatch(self):
        self.rewrite(self.candidate,lambda e:e[0].update(filters=['different']))
        with self.assertRaisesRegex(ValueError,'runtime'):self.compare()
        self.rewrite(self.candidate,lambda e:e[0].update(filters=['input','Vcur']))
        with self.candidate_model.open('ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'source changed'):self.compare()

    def test_actual_mcp_read_only_localization(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root)],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    tool=next(t for t in (await session.list_tools()).tools if t.name=='trace_locate_divergence')
                    self.assertTrue(tool.annotations.readOnlyHint)
                    r=await session.call_tool(tool.name,{'reference_trace_file':str(self.reference),'candidate_trace_file':str(self.candidate)})
                    self.assertFalse(r.isError,r.content)
                    self.assertEqual(r.structuredContent['first_divergence']['matrix_localization']['rows'][0]['output_channel'],3)
        asyncio.run(run())
