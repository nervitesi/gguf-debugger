import asyncio,errno,os,sys,unittest
from pathlib import Path
from unittest.mock import patch
import test_f16_readout_rows as fixtures
from gguf_debugger.f16_readout_rows_cow import export_cow_f16_readout_rows as export
from gguf_debugger.f16_readout_rows import export_f16_readout_rows as stream
from gguf_debugger.last_ffn import sha
from gguf_debugger.provenance import source_stat

@unittest.skipUnless(sys.platform=='darwin','Darwin clonefile required')
class CowReadoutRowsTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.MultiF16ReadoutRowsTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.root=self.f.root;self.out=self.root/'cow.gguf';self.preview=self.f.preview()
    def call(self,**kwargs):
        return export(self.f.source,self.out,source_sha256=self.f.digest,rows=self.f.rows,expected_sha256=self.preview['sha256'],**kwargs)
    def clean_private(self):self.assertEqual(list(self.root.glob('.gguf-cow-*')),[])
    def test_clone_export_matches_stream_bytes_and_source_identity(self):
        before=source_stat(self.f.source);r=self.call();ordinary=self.root/'stream.gguf'
        stream(self.f.source,ordinary,source_sha256=self.f.digest,rows=self.f.rows,expected_sha256=self.preview['sha256'])
        self.assertEqual(self.out.read_bytes(),ordinary.read_bytes());self.assertEqual(source_stat(self.f.source),before)
        self.assertNotEqual(self.out.stat().st_ino,self.f.source.stat().st_ino);self.assertEqual(self.out.stat().st_nlink,1)
        self.assertFalse(r['full_copy_fallback']);self.assertFalse(r['source_hardlinked']);self.clean_private()
    def test_existing_destination_symlink_and_source_overwrite_rejected(self):
        self.out.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):self.call()
        self.assertEqual(self.out.read_bytes(),b'keep');self.out.unlink();self.out.symlink_to(self.root/'missing')
        with self.assertRaises(FileExistsError):self.call()
        with self.assertRaises(ValueError):export(self.f.source,self.f.source,source_sha256=self.f.digest,rows=self.f.rows,expected_sha256=self.preview['sha256'])
        self.clean_private()
    def test_wrong_expected_SHA_leaves_no_output_or_temporary(self):
        with self.assertRaises(ValueError):export(self.f.source,self.out,source_sha256=self.f.digest,rows=self.f.rows,expected_sha256='0'*64)
        self.assertFalse(self.out.exists());self.clean_private()
    def test_clone_ENOSPC_or_unsupported_never_falls_back(self):
        for code in (errno.ENOSPC,errno.ENOTSUP):
            with self.subTest(code=code),patch('gguf_debugger.f16_readout_rows_cow._clone',side_effect=OSError(code,'injected')):
                with self.assertRaises(OSError):self.call()
            self.assertFalse(self.out.exists());self.clean_private()
    def test_fsync_ENOSPC_cleans_partial_clone_before_publication(self):
        before=source_stat(self.f.source)
        with patch('gguf_debugger.f16_readout_rows_cow.os.fsync',side_effect=OSError(errno.ENOSPC,'injected')):
            with self.assertRaises(OSError):self.call()
        self.assertEqual(source_stat(self.f.source),before);self.assertFalse(self.out.exists());self.clean_private()
    def test_low_reserve_rejected_before_clone(self):
        with patch('gguf_debugger.f16_readout_rows_cow.shutil.disk_usage',return_value=type('Usage',(),{'free':1})()),patch('gguf_debugger.f16_readout_rows_cow._clone') as clone:
            with self.assertRaises(ValueError):self.call()
            clone.assert_not_called()
        self.clean_private()
    def test_late_source_or_private_clone_change_prevents_publication(self):
        def private_mutation():
            p=next(self.root.glob('.gguf-cow-*/candidate.gguf'))
            with p.open('r+b') as f:f.seek(-1,2);f.write(b'\1')
        with self.assertRaises(ValueError):self.call(pre_publish=private_mutation)
        self.assertFalse(self.out.exists());self.clean_private()
        def source_mutation():
            with self.f.source.open('r+b') as f:f.seek(-1,2);f.write(b'\1')
        with self.assertRaises(ValueError):self.call(pre_publish=source_mutation)
        self.assertFalse(self.out.exists());self.clean_private()
    def test_destination_created_at_publication_is_preserved(self):
        with self.assertRaises(FileExistsError):self.call(pre_publish=lambda:self.out.write_bytes(b'other-writer'))
        self.assertEqual(self.out.read_bytes(),b'other-writer');self.clean_private()
    def test_MCP_preview_export_and_outside_root_guard(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.f16_readout_rows_cow','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();args={'file':str(self.f.source),'source_sha256':self.f.digest,'rows':self.f.rows}
                    p=await s.call_tool('model_preview_cow_f16_output_rows',args);self.assertFalse(p.isError)
                    result=await s.call_tool('model_export_cow_f16_output_rows',{**args,'expected_sha256':p.structuredContent['sha256']});self.assertFalse(result.isError)
                    self.assertEqual(sha(result.structuredContent['file']),self.preview['sha256'])
                    bad=await s.call_tool('model_preview_cow_f16_output_rows',{**args,'file':sys.executable});self.assertTrue(bad.isError)
        before=source_stat(self.f.source);asyncio.run(run());self.assertEqual(source_stat(self.f.source),before)
