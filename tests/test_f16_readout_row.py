import asyncio,hashlib,json,os,struct,subprocess,sys,tempfile,unittest
from dataclasses import replace
from pathlib import Path
from fixture_gguf import _tiny_llama,make_gguf
from gguf_debugger.reader import GGUF
from gguf_debugger.last_ffn import sha
from gguf_debugger.provenance import source_stat
from gguf_debugger.f16_readout_row import preview_f16_readout_row,export_f16_readout_row


class F16ReadoutRowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        tensors,meta=_tiny_llama();tensors=[replace(t,payload=struct.pack('<8320f',*([1.]+[0.]*31)*260)) if t.name=='token_embd.weight' else t for t in tensors];self.tensors=[replace(t,kind=1,payload=struct.pack('<8320e',*([0.]*8320))) if t.name=='output.weight' else t for t in tensors];self.meta=meta
        self.source=make_gguf(self.tensors,meta).write(self.root/'source.gguf');self.values=[0.]*32;self.values[0]=2.
        self.args={'source_sha256':sha(self.source),'row_id':3,'source_row_sha256':hashlib.sha256(bytes(64)).hexdigest(),'values':self.values}

    def export(self,**kwargs):
        preview=preview_f16_readout_row(self.source,**self.args);dest=self.root/'out.gguf'
        return dest,export_f16_readout_row(self.source,dest,**self.args,expected_sha256=preview['sha256'],**kwargs)

    def test_only_selected_two_byte_cells_change_entire_file_exact_elsewhere(self):
        stamp=source_stat(self.source);before=self.source.read_bytes();dest,r=self.export();after=dest.read_bytes()
        offset=r['row_file_offset'];self.assertEqual(before[:offset],after[:offset]);self.assertEqual(before[offset+64:],after[offset+64:])
        self.assertEqual(after[offset:offset+64],struct.pack('<32e',*self.values));self.assertEqual(len(before),len(after))
        self.assertEqual(source_stat(self.source),stamp);self.assertEqual(sha(dest),r['sha256']);self.assertFalse(r['native_effect_verified'])
        with GGUF(dest) as m:self.assertEqual(m.tensor('output.weight')['type'],'F16')

    def test_refuses_implicit_rounding_nonfinite_overflow_and_bad_row(self):
        for vals in ([.1]*32,[float('nan')]*32,[1e10]*32,[True]*32,[0.]*31):
            with self.assertRaises(ValueError):preview_f16_readout_row(self.source,**{**self.args,'values':vals})
        for row in (True,-1,260,3.5):
            with self.assertRaises(ValueError):preview_f16_readout_row(self.source,**{**self.args,'row_id':row})

    def test_wrong_whole_row_or_preview_hash_prevents_output(self):
        for key in ('source_sha256','source_row_sha256'):
            with self.assertRaises(ValueError):preview_f16_readout_row(self.source,**{**self.args,key:'0'*64})
        dest=self.root/'out.gguf'
        with self.assertRaises(ValueError):export_f16_readout_row(self.source,dest,**self.args,expected_sha256='0'*64)
        self.assertFalse(dest.exists())

    def test_existing_destination_and_source_overwrite_rejected(self):
        self.export()
        with self.assertRaises(FileExistsError):self.export()
        p=preview_f16_readout_row(self.source,**self.args)
        with self.assertRaises(ValueError):export_f16_readout_row(self.source,self.source,**self.args,expected_sha256=p['sha256'])

    def test_late_source_mutation_prevents_atomic_publication(self):
        def mutate():
            with self.source.open('r+b') as f:f.seek(-1,2);f.write(b'\1')
        with self.assertRaises(ValueError):self.export(pre_publish=mutate)
        self.assertFalse((self.root/'out.gguf').exists())

    def test_tied_or_F32_readout_rejected(self):
        for label,tensors in [('tied',[t for t in self.tensors if t.name!='output.weight']),('F32',[replace(t,kind=0,payload=bytes(8320*4)) if t.name=='output.weight' else t for t in self.tensors])]:
            source=make_gguf(tensors,self.meta).write(self.root/(label+'.gguf'))
            with self.assertRaises(ValueError):preview_f16_readout_row(source,**{**self.args,'source_sha256':sha(source)})

    @unittest.skipUnless(os.environ.get('GGUF_DEBUG_NATIVE'),'Native tracer configured')
    def test_actual_native_only_edited_logit_changes(self):
        dest,_=self.export()
        for label,path in [('source',self.source),('edited',dest)]:
            subprocess.run([os.environ['GGUF_DEBUG_NATIVE'],'--model',str(path),'--prompt','Hi','--output',str(self.root/(label+'.jsonl')),'--n-predict','0','--ctx-size','128','--threads','2','--gpu-layers','0','--save-logits','--no-trace','--no-replay-compare'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,timeout=30)
        a=(self.root/'source.jsonl.logits.bin').read_bytes();b=(self.root/'edited.jsonl.logits.bin').read_bytes()
        self.assertEqual(a[:12],b[:12]);self.assertEqual(a[16:],b[16:]);self.assertNotEqual(a[12:16],b[12:16])

    def test_actual_MCP_preview_export_and_root_bound(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def request():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.f16_readout_row','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();self.assertEqual({t.name for t in (await s.list_tools()).tools},{'model_preview_f16_output_row','model_export_f16_output_row'})
                    args={'file':str(self.source),**self.args};p=await s.call_tool('model_preview_f16_output_row',args);self.assertFalse(p.isError)
                    r=await s.call_tool('model_export_f16_output_row',{**args,'expected_sha256':p.structuredContent['sha256']});self.assertFalse(r.isError)
                    self.assertEqual(sha(r.structuredContent['file']),p.structuredContent['sha256'])
                    outside=await s.call_tool('model_preview_f16_output_row',{**args,'file':sys.executable});self.assertTrue(outside.isError)
        asyncio.run(request())
