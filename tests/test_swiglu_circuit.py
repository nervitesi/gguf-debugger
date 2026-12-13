import tempfile,unittest
from pathlib import Path
import numpy as np
from test_ffn_expansion import fixture
from gguf_debugger.ffn_expansion import preview_zero_ffn_expansion,export_zero_ffn_expansion
from gguf_debugger.swiglu_circuit import preview_swiglu_circuit,export_swiglu_circuit
from gguf_debugger.reader import GGUF
from gguf_debugger.last_ffn import sha


class SwiGLUCircuitWriterTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        original=fixture(self.root/'original.gguf');preview=preview_zero_ffn_expansion(original)
        self.source=self.root/'source.gguf';export_zero_ffn_expansion(original,self.source,expected_sha256=preview['sha256'])
        self.g=np.array([[1.25,-2.5,3.75],[4.,-0.,-5.]],dtype=float);self.u=self.g/3;self.d=np.array([[.1,.2],[.3,.4],[.5,.6]])
        self.digest=sha(self.source)

    def preview(self,**kw):return preview_swiglu_circuit(self.source,4,kw.get('g',self.g),self.u,self.d,source_sha256=self.digest)

    def export(self,path,**kw):return export_swiglu_circuit(self.source,path,4,self.g,self.u,self.d,source_sha256=self.digest,expected_sha256=kw.get('expected',self.preview()['sha256']),pre_publish=kw.get('callback'))

    def test_exact_patch_and_all_other_source_bytes_preserved(self):
        before=self.source.read_bytes();out=self.root/'out.gguf';preview=self.preview();result=self.export(out);after=out.read_bytes()
        self.assertEqual(sha(out),preview['sha256']);self.assertEqual(len(before),len(after));self.assertEqual(self.source.read_bytes(),before)
        self.assertEqual(result['selected_coefficient_slots'],18)
        allowed=set()
        with GGUF(self.source) as source,GGUF(out) as candidate:
            self.assertTrue(candidate.validate()['complete']);self.assertEqual(candidate.tensor_count,source.tensor_count)
            for part,v,kind in [('gate',self.g,'<f2'),('up',self.u,'<f2'),('down',self.d,'<f4')]:
                t=source.tensor('blk.1.ffn_'+part+'.weight');offset=t['file_offset']
                if part=='down':
                    for row in range(3):
                        start=offset+(row*36+4)*4;blob=v[row].astype(kind).tobytes();self.assertEqual(after[start:start+len(blob)],blob);allowed.update(range(start,start+len(blob)))
                else:
                    start=offset+4*3*2;blob=v.astype(kind).tobytes();self.assertEqual(after[start:start+len(blob)],blob);allowed.update(range(start,start+len(blob)))
        self.assertTrue(all(a==b or i in allowed for i,(a,b) in enumerate(zip(before,after))))

    def test_nonzero_or_old_cells_and_shape_rejected(self):
        out=self.root/'out.gguf';self.export(out)
        with self.assertRaisesRegex(ValueError,'positive zero'):preview_swiglu_circuit(out,4,self.g,self.u,self.d,source_sha256=sha(out))
        with self.assertRaises(ValueError):preview_swiglu_circuit(self.source,0,self.g,self.u,self.d,source_sha256=self.digest)
        for bad in (np.zeros((17,3)),np.zeros((2,2)),np.full((2,3),np.nan),np.full((2,3),4097)):
            with self.subTest(shape=bad.shape),self.assertRaises(ValueError):self.preview(g=bad)

    def test_wrong_digest_and_existing_output_never_overwritten(self):
        out=self.root/'out.gguf'
        with self.assertRaises(ValueError):self.export(out,expected='0'*64)
        self.assertFalse(out.exists())
        self.export(out);before=out.read_bytes()
        with self.assertRaises(FileExistsError):self.export(out)
        self.assertEqual(before,out.read_bytes())
        with self.assertRaises(FileExistsError):self.export(self.source)
        self.assertEqual(sha(self.source),self.digest)

    def test_callback_failure_or_source_mutation_cannot_publish(self):
        out=self.root/'out.gguf'
        def reject():raise ValueError('frozen dependency changed')
        with self.assertRaisesRegex(ValueError,'frozen dependency'):self.export(out,callback=reject)
        self.assertFalse(out.exists())
        def mutate():
            blob=self.source.read_bytes();self.source.write_bytes(blob[:-1]+bytes([blob[-1]^1]))
        with self.assertRaisesRegex(ValueError,'Source changed'):self.export(out,callback=mutate)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.*.tmp')))

    def test_input_source_sha_required_before_any_output(self):
        with self.assertRaisesRegex(ValueError,'SHA'):preview_swiglu_circuit(self.source,4,self.g,self.u,self.d,source_sha256='0'*64)
        with self.assertRaises(ValueError):export_swiglu_circuit(self.source,self.root/'out',4,self.g,self.u,self.d,source_sha256=self.digest,expected_sha256=None)


if __name__=='__main__':unittest.main()
