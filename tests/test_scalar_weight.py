import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_llama
from gguf_debugger.reader import GGUF
from gguf_debugger.provenance import source_stat
from gguf_debugger.scalar_weight import plan_scalar_weight,export_scalar_weight


class ScalarWeightTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.source=write_tiny_llama(self.root/'source.gguf')
        with GGUF(self.source) as model:self.tensor=model.tensor('output.weight')
        self.offset=self.tensor['file_offset']+128
        self.records=[self.record(str(i),x) for i,x in enumerate((1,2,3,4,0))]
        def terms(indices):return [{'recording_file':str(self.records[i]),'coefficient':.5} for i in indices]
        self.constraints=[{'role':'edit','terms':terms([0,1]),'desired_output':6},
                          {'role':'edit','terms':terms([2,3]),'desired_output':14},
                          {'role':'preserve','terms':[{'recording_file':str(self.records[4]),'coefficient':1.}]}]

    def record(self,name,x):
        path=self.root/(name+'.json');sidecar=self.root/(name+'.jsonl.data.bin')
        inputs=[x,1]+[0]*30
        sidecar.write_bytes(struct.pack('<32f',*inputs)+bytes(128))
        def storage(offset):return {'data_file':sidecar.name,'offset_bytes':offset,'bytes':128}
        packet={'file_mapping':{'status':'mapped','source':str(self.source),'source_stat':source_stat(self.source),
                  'tensor':'output.weight','row_bytes':128,'rows':[{'output_channel':1,'row_file_offset':self.offset}]},
                'weight_view':{'status':'observed','operands_recorded':True,'data_byte_order':'little',
                  'activation_revision':0,'weight_type':'f32','weight_shape':[32,260,1,1],
                  'column_start':0,'column_count':2,'row_start':1,'matrix_expert_id':None,
                  'graph_epoch':1,'token_row':0,'weight_name':'output.weight',
                  'input_storage':storage(0),'input_values':inputs[:2],
                  'rows':[{'output_channel':1,'weights':[0,0],'weight_storage':storage(128),
                           'decoded_f32_dot':0.,'observed_output':0.}]}}
        path.write_text(json.dumps(packet));return path

    def allowed(self,p):
        p=Path(p).resolve(strict=True)
        if not p.is_relative_to(self.root):raise ValueError('Outside roots')
        return p

    def plan(self,**kwargs):
        return plan_scalar_weight(self.constraints,1,None,self.root/'plan.json',self.allowed,**kwargs)

    def test_unique_internal_entry_and_exact_aggregation(self):
        r=self.plan();self.assertEqual(r['selected']['column'],0)
        self.assertEqual(r['selected']['after_f32'],4.)
        self.assertEqual(r['selected']['sensitivities'],[1.5,3.5,0.])
        self.assertEqual(r['selected']['predicted_outputs'],[6.,14.,0.])
        self.assertEqual(r['file_offset'],self.offset)
        self.assertEqual(r['candidate_diagnostics'][1]['status'],'incompatible')
        self.assertFalse(r['snapshot_is_current']);self.assertIsNone(r['pause_id'])
        exported=export_scalar_weight(r['recording_file'],self.root/'repaired.gguf',self.allowed)
        self.assertTrue(exported['all_other_file_bytes_identical'])
        before=self.source.read_bytes();after=Path(exported['file']).read_bytes()
        self.assertEqual(after[:self.offset],before[:self.offset]);self.assertEqual(after[self.offset+4:],before[self.offset+4:])
        self.assertEqual(after[self.offset:self.offset+4],struct.pack('<f',4.))

    def test_ambiguity_conflict_noop_and_uninformative_fail(self):
        for constraints,pattern,columns in [([{'terms':[{'recording_file':str(self.records[0])}],'desired_output':4}],'Ambiguous',None),
                                    ([{'terms':[{'recording_file':str(self.records[4])}],'desired_output':4}],'No compatible',[0]),
                                    ([{'terms':[{'recording_file':str(self.records[0])}],'desired_output':0}],'already satisfied',None)]:
            with self.assertRaisesRegex(ValueError,pattern):
                plan_scalar_weight(constraints,1,columns,self.root/'bad.json',self.allowed)
        self.constraints[1]['desired_output']=15
        with self.assertRaisesRegex(ValueError,'No compatible'):self.plan()

    def test_tampered_plan_preview_and_changed_source_fail(self):
        r=self.plan();p=Path(r['recording_file']);body=json.loads(p.read_text());body['selected']['after_f32']=99
        p.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError,'recomputed'):
            export_scalar_weight(p,self.root/'bad.gguf',self.allowed)
        packet=json.loads(self.records[0].read_text());packet['weight_view']['input_values'][0]=77
        self.records[0].write_text(json.dumps(packet))
        with self.assertRaisesRegex(ValueError,'preview'):self.plan()

    def test_delta_bound_and_invalid_term_budgets(self):
        with self.assertRaisesRegex(ValueError,'No compatible'):self.plan(max_abs_delta=.1)
        bad=[{'terms':[{'recording_file':'missing'}]*33,'desired_output':1}]
        with self.assertRaisesRegex(ValueError,'32 total'):
            plan_scalar_weight(bad,1,None,self.root/'bad.json',self.allowed)
        for value in (float('nan'),True,101.):
            self.constraints[0]['terms'][0]['coefficient']=value
            with self.assertRaises(ValueError):self.plan()

    def test_activation_edit_kernel_residual_and_truncated_input_rejected(self):
        original=self.records[0].read_text();packet=json.loads(original)
        packet['weight_view']['activation_revision']=1;self.records[0].write_text(json.dumps(packet))
        with self.assertRaises(ValueError):self.plan()
        packet=json.loads(original);packet['weight_view']['rows'][0]['observed_output']=.1
        self.records[0].write_text(json.dumps(packet))
        with self.assertRaisesRegex(ValueError,'inconsistent'):self.plan()
        self.records[0].write_text(original)
        (self.root/'0.jsonl.data.bin').write_bytes(b'bad')
        with self.assertRaises(ValueError):self.plan()

    def test_missing_channel_outside_roots_and_overwrite(self):
        with self.assertRaisesRegex(ValueError,'missing'):
            plan_scalar_weight(self.constraints,2,None,self.root/'bad.json',self.allowed)
        r=self.plan()
        with self.assertRaisesRegex(ValueError,'source overwrite'):
            export_scalar_weight(r['recording_file'],self.source,self.allowed)
        target=self.root/'exists.gguf';target.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):export_scalar_weight(r['recording_file'],target,self.allowed)
        original=self.records[0].read_text();packet=json.loads(original)
        packet['file_mapping']['source']=str(self.root.parent);self.records[0].write_text(json.dumps(packet))
        with self.assertRaisesRegex(ValueError,'Outside'):self.plan()

    def test_actual_mcp_plan_and_export(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root)],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    result=await session.call_tool('model_plan_scalar_weight',{'constraints':self.constraints,'output_channel':1})
                    self.assertFalse(result.isError,result.content)
                    self.assertEqual(result.structuredContent['selected']['column'],0)
                    exported=await session.call_tool('model_export_scalar_weight',{'recording_file':result.structuredContent['recording_file']})
                    self.assertFalse(exported.isError,exported.content)
                    self.assertEqual(exported.structuredContent['after_f32'],4.)
        asyncio.run(run())
