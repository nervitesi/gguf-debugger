from dataclasses import replace
import json
from pathlib import Path
import struct
import tempfile
import unittest

from fixture_gguf import _tiny_llama,make_gguf
from gguf_debugger.last_ffn import sha
from gguf_debugger.mixed_ffn import export_mixed_ffn
from gguf_debugger.reader import GGUF


class MixedFFNTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        tensors,metadata=_tiny_llama();tensors=[replace(t,kind=1,payload=struct.pack('<2048e',*([.25]*2048))) if t.name=='blk.0.ffn_down.weight' else t for t in tensors]
        self.source=make_gguf(tensors,metadata).write(self.root/'source.gguf')
        with GGUF(self.source) as m:self.tensor=m.tensor('blk.0.ffn_down.weight')
        self.patch=self.root/'patch.json';self.data={'schema':1,'method':'mixed_last_ffn_f32_v70','source_sha256':sha(self.source),'tensor':self.tensor,'columns':[1], 'factors':[{'direction':[1.]+[0.]*31,'solution':[.125]}]};self.write()
    def write(self):self.patch.write_text(json.dumps(self.data))
    def test_sparse_update_type_geometry_and_all_other_payloads(self):
        output=self.root/'edited.gguf';r=export_mixed_ffn(self.source,self.patch,output)
        self.assertEqual(r['changed_numeric_coefficients'],1);self.assertEqual(r['stored_delta_l2'],.125)
        with GGUF(output) as new,GGUF(self.source) as old:
            target=new.tensor(self.tensor['name']);self.assertEqual(target['type'],'F32')
            with output.open('rb') as f:f.seek(target['file_offset']);v=struct.unpack('<2048f',f.read(8192))
            self.assertEqual(v[1],.375);self.assertEqual(v[0],.25)
            for t in old.tensors(limit=100)['items']:
                if t['name']==target['name']:continue
                u=new.tensor(t['name'])
                with self.source.open('rb') as a,output.open('rb') as b:
                    a.seek(t['file_offset']);b.seek(u['file_offset']);self.assertEqual(a.read(t['nbytes']),b.read(u['nbytes']))
    def test_conversion_only_is_exact_and_no_clobber(self):
        output=self.root/'converted.gguf';r=export_mixed_ffn(self.source,self.patch,output,conversion_only=True)
        self.assertEqual(r['changed_numeric_coefficients'],0);self.assertEqual(r['stored_delta_l2'],0)
        with self.assertRaises(FileExistsError):export_mixed_ffn(self.source,self.patch,output)
        with self.assertRaises(ValueError):export_mixed_ffn(self.source,self.patch,self.source)
    def test_stale_source_bad_geometry_nonfinite_and_large_delta_refused(self):
        for key,value in [('source_sha256','0'*64),('columns',[64]),('factors',[{'direction':[float('nan')]*32,'solution':[1]}]),('factors',[{'direction':[1.]*32,'solution':[100.]}])]:
            initial=self.data[key];self.data[key]=value;self.write()
            with self.assertRaises(ValueError):export_mixed_ffn(self.source,self.patch,self.root/'bad.gguf')
            self.assertFalse((self.root/'bad.gguf').exists());self.data[key]=initial

    def test_reproducer_requires_exact_final_sha_before_publication(self):
        from experiments.rebuild_python_mixed import rebuild
        known=export_mixed_ffn(self.source,self.patch,self.root/'known.gguf')
        output=self.root/'rebuilt.gguf';result=rebuild(self.source,self.patch,output,known['sha256'])
        self.assertTrue(result['expected_sha256_verified_before_publication']);self.assertEqual(sha(output),known['sha256'])
        bad=self.root/'bad-hash.gguf'
        with self.assertRaises(ValueError):rebuild(self.source,self.patch,bad,'0'*64)
        self.assertFalse(bad.exists());self.assertEqual(list(self.root.glob('.mixed-rebuild-*')),[])
        with self.assertRaises(FileExistsError):rebuild(self.source,self.patch,output,known['sha256'])
