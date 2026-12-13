import asyncio,copy,hashlib,os,struct,sys,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from fixture_gguf import _tiny_llama,make_gguf
from gguf_debugger.f16_readout_rows import preview_f16_readout_rows,export_f16_readout_rows
from gguf_debugger.provenance import source_stat
from gguf_debugger.last_ffn import sha


class MultiF16ReadoutRowsTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name).resolve()
        tensors,meta=_tiny_llama();tensors=[replace(t,kind=1,payload=bytes(8320*2)) if t.name=='output.weight' else t for t in tensors]
        self.source=make_gguf(tensors,meta).write(self.root/'source.gguf');self.digest=sha(self.source)
        self.rows=[{'row_id':7,'source_row_sha256':hashlib.sha256(bytes(64)).hexdigest(),'values':[-.5]+[0.]*31},
                   {'row_id':3,'source_row_sha256':hashlib.sha256(bytes(64)).hexdigest(),'values':[2.]+[0.]*31}]

    def preview(self,rows=None):return preview_f16_readout_rows(self.source,source_sha256=self.digest,rows=self.rows if rows is None else rows)

    def test_one_file_has_exact_disjoint_patches_and_every_other_byte_is_preserved(self):
        before=self.source.read_bytes();stamp=source_stat(self.source);preview=self.preview();dest=self.root/'out.gguf'
        r=export_f16_readout_rows(self.source,dest,source_sha256=self.digest,rows=self.rows,expected_sha256=preview['sha256'])
        expected=bytearray(before)
        for item in r['rows']:
            patch=next(p for p in self.rows if p['row_id']==item['row_id']);offset=item['file_offset'];expected[offset:offset+64]=struct.pack('<32e',*patch['values'])
        self.assertEqual(dest.read_bytes(),bytes(expected));self.assertEqual(self.source.read_bytes(),before);self.assertEqual(source_stat(self.source),stamp)
        self.assertEqual([p['row_id'] for p in r['rows']],[3,7]);self.assertEqual(r['row_count'],2);self.assertEqual(r['sha256'],sha(dest));self.assertFalse(r['native_effect_verified'])

    def test_signed_zero_counts_as_a_changed_stored_cell(self):
        rows=copy.deepcopy(self.rows[:1]);rows[0]['values']=[-0.]+[0.]*31;r=self.preview(rows)
        self.assertEqual(r['changed_cells'],1);self.assertEqual(r['changed_bytes'],1)

    def test_duplicate_unknown_fields_bad_dtype_precision_and_row_hash_are_rejected(self):
        bad=[self.rows*2,[],self.rows*33]
        for key,value in [('row_id',True),('source_row_sha256','0'*64),('values',[.1]*32),('values',[float('inf')]*32)]:
            row=copy.deepcopy(self.rows[0]);row[key]=value;bad.append([row])
        row=copy.deepcopy(self.rows[0]);row['unexpected']=1;bad.append([row])
        for rows in bad:
            with self.subTest(rows=rows[:1]),self.assertRaises(ValueError):self.preview(rows)

    def test_wrong_preview_existing_destination_and_source_overwrite_are_rejected(self):
        dest=self.root/'out.gguf';p=self.preview()
        with self.assertRaises(ValueError):export_f16_readout_rows(self.source,dest,source_sha256=self.digest,rows=self.rows,expected_sha256='0'*64)
        self.assertFalse(dest.exists());dest.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):export_f16_readout_rows(self.source,dest,source_sha256=self.digest,rows=self.rows,expected_sha256=p['sha256'])
        self.assertEqual(dest.read_bytes(),b'keep')
        with self.assertRaises(ValueError):export_f16_readout_rows(self.source,self.source,source_sha256=self.digest,rows=self.rows,expected_sha256=p['sha256'])

    def test_late_source_change_prevents_atomic_publication(self):
        p=self.preview();dest=self.root/'out.gguf'
        def mutate():
            with self.source.open('r+b') as f:f.seek(-1,2);f.write(b'\1')
        with self.assertRaises(ValueError):export_f16_readout_rows(self.source,dest,source_sha256=self.digest,rows=self.rows,expected_sha256=p['sha256'],pre_publish=mutate)
        self.assertFalse(dest.exists())

    def test_actual_MCP_preview_export_multirow_roundtrip(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.f16_readout_rows','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();args={'file':str(self.source),'source_sha256':self.digest,'rows':self.rows}
                    p=await s.call_tool('model_preview_f16_output_rows',args);self.assertFalse(p.isError)
                    e=await s.call_tool('model_export_f16_output_rows',{**args,'expected_sha256':p.structuredContent['sha256']});self.assertFalse(e.isError)
                    self.assertEqual(sha(e.structuredContent['file']),p.structuredContent['sha256']);self.assertEqual(e.structuredContent['row_count'],2)
                    outside=await s.call_tool('model_preview_f16_output_rows',{**args,'file':str(self.root.parent/'outside.gguf')});self.assertTrue(outside.isError)
        asyncio.run(run())
