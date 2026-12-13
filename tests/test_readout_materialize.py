import os,struct,subprocess,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from fixture_gguf import _tiny_llama,make_gguf,Tensor
from gguf_debugger.readout_materialize import preview_readout_materialization,export_readout_materialization
from gguf_debugger.last_ffn import sha
from gguf_debugger.provenance import source_stat
from gguf_debugger.reader import GGUF


class ReadoutMaterializationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        tensors,metadata=_tiny_llama();self.metadata=metadata
        self.tensors=[t for t in tensors if t.name!='output.weight']
        self.source=self.build('source.gguf',1)

    def build(self,name,kind):
        width,vocab=32,260;fmt='e' if kind==1 else 'f';values=[((i%31)-15)/32 for i in range(width*vocab)]
        tensors=[replace(t,kind=kind,payload=struct.pack('<'+str(len(values))+fmt,*values)) if t.name=='token_embd.weight' else t for t in self.tensors]
        return make_gguf(tensors,self.metadata).write(self.root/name)

    def export(self,source=None,**kwargs):
        source=source or self.source;p=preview_readout_materialization(source,source_sha256=sha(source));dest=self.root/'untied.gguf'
        return dest,export_readout_materialization(source,dest,source_sha256=sha(source),expected_sha256=p['sha256'],**kwargs)

    def test_F16_metadata_directory_all_old_region_and_appended_head_exact(self):
        stamp=source_stat(self.source);dest,r=self.export()
        self.assertEqual(source_stat(self.source),stamp);self.assertEqual(sha(dest),r['sha256'])
        with GGUF(self.source) as a,GGUF(dest) as b:
            self.assertEqual(b.tensor_count,a.tensor_count+1);self.assertEqual(a.metadata_end,b.metadata_end)
            self.assertEqual(self.source.read_bytes()[24:a.metadata_end],dest.read_bytes()[24:b.metadata_end])
            self.assertEqual(self.source.read_bytes()[a.metadata_end:a.tensor_info_end],dest.read_bytes()[b.metadata_end:a.tensor_info_end])
            self.assertEqual(self.source.read_bytes()[a.data_offset:],dest.read_bytes()[b.data_offset:b.data_offset+a.size_bytes-a.data_offset])
            emb=b.tensor('token_embd.weight');out=b.tensor('output.weight');blob=dest.read_bytes()
            self.assertEqual(blob[emb['file_offset']:emb['file_offset']+emb['nbytes']],blob[out['file_offset']:out['file_offset']+out['nbytes']]);self.assertEqual(out['type'],'F16')
        self.assertFalse(r['new_weight_fit']);self.assertFalse(r['native_equivalence_verified'])

    def test_F32_dtype_preserved(self):
        dest,r=self.export(self.build('f32.gguf',0));self.assertEqual(r['output_type'],'F32')
        with GGUF(dest) as m:self.assertEqual(m.tensor('output.weight')['type'],'F32')

    def test_preview_SHA_no_overwrite_or_wrong_source(self):
        p=preview_readout_materialization(self.source,source_sha256=sha(self.source));dest=self.root/'out.gguf'
        with self.assertRaises(ValueError):export_readout_materialization(self.source,dest,source_sha256=sha(self.source),expected_sha256='0'*64)
        self.assertFalse(dest.exists())
        with self.assertRaises(ValueError):preview_readout_materialization(self.source,source_sha256='0'*64)
        self.assertEqual(sha(self.source),p['source_sha256'])
        self.export()
        with self.assertRaises(FileExistsError):self.export()

    def test_existing_head_rejected(self):
        dest,_=self.export()
        with self.assertRaises(ValueError):preview_readout_materialization(dest,source_sha256=sha(dest))

    def test_late_source_mutation_prevents_publication(self):
        original=self.source.read_bytes();stamp=self.source.stat()
        def mutate():
            with self.source.open('r+b') as out:out.seek(-1,2);out.write(bytes([original[-1]^1]))
            os.utime(self.source,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        with self.assertRaises(ValueError):self.export(pre_publish=mutate)
        self.assertFalse((self.root/'untied.gguf').exists())

    @unittest.skipUnless(os.environ.get('GGUF_DEBUG_NATIVE'),'Native tracer configured')
    def test_actual_tied_and_untied_greedy_native_logits_bitwise(self):
        dest,_=self.export()
        for label,path in (('tied',self.source),('untied',dest)):
            output=self.root/(label+'.jsonl')
            subprocess.run([os.environ['GGUF_DEBUG_NATIVE'],'--model',str(path),'--prompt','Hi','--output',str(output),'--ctx-size','128','--n-predict','4','--threads','2','--save-logits','--no-trace','--no-replay-compare'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,timeout=30)
        self.assertEqual((self.root/'tied.jsonl.logits.bin').read_bytes(),(self.root/'untied.jsonl.logits.bin').read_bytes())

    def test_quantized_embeddings_or_split_metadata_rejected(self):
        from fixture_gguf import UINT16
        tensors=[replace(t,kind=2,payload=bytes(18*260)) if t.name=='token_embd.weight' else t for t in self.tensors]
        quant=make_gguf(tensors,self.metadata).write(self.root/'quant.gguf')
        with self.assertRaises(ValueError):preview_readout_materialization(quant,source_sha256=sha(quant))
        split=make_gguf(self.tensors,self.metadata+[('split.count',UINT16,2)]).write(self.root/'split.gguf')
        with self.assertRaises(ValueError):preview_readout_materialization(split,source_sha256=sha(split))

    def test_actual_MCP_preview_and_atomic_export(self):
        import asyncio,json,sys
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def request():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.readout_materialize','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();names={t.name for t in (await session.list_tools()).tools};self.assertEqual(names,{'model_preview_untied_readout','model_export_untied_readout'})
                    args={'file':str(self.source),'source_sha256':sha(self.source)}
                    p=await session.call_tool('model_preview_untied_readout',args);self.assertFalse(p.isError);preview=p.structuredContent;self.assertFalse(preview['new_model_written'])
                    exported=await session.call_tool('model_export_untied_readout',{**args,'expected_sha256':preview['sha256']});self.assertFalse(exported.isError)
                    result=exported.structuredContent;self.assertEqual(sha(result['file']),preview['sha256']);self.assertFalse(result['native_equivalence_verified'])
        asyncio.run(request())
