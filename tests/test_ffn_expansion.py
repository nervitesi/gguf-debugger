from pathlib import Path
import struct
import tempfile
import unittest
from fixture_gguf import Tensor,make_gguf,STRING,UINT32
from gguf_debugger.ffn_expansion import preview_zero_ffn_expansion,export_zero_ffn_expansion
from gguf_debugger.last_ffn import sha
from gguf_debugger.reader import GGUF


def fixture(path,auxiliary=False):
    tensors=[Tensor('other.weight',(2,),0,struct.pack('<2f',1.,-0.))]
    for layer in range(2):
        for part in ('gate','up','down'):
            kind=0 if part=='down' else 1; fmt='f' if kind==0 else 'e'
            dims=(4,3) if part=='down' else (3,4)
            vals=[-0.,1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,11.]
            tensors.append(Tensor(f'blk.{layer}.ffn_{part}.weight',dims,kind,struct.pack('<12'+fmt,*vals)))
    if auxiliary:tensors.append(Tensor('blk.0.ffn_up.bias',(4,),0,bytes(16)))
    return make_gguf(tensors,[('general.architecture',STRING,'qwen2'),('qwen2.block_count',UINT32,2),
        ('qwen2.embedding_length',UINT32,3),('qwen2.feed_forward_length',UINT32,4)]).write(path)


class FFNExpansionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=fixture(self.root/'source.gguf')

    def test_exact_old_coefficients_padding_and_metadata(self):
        before=self.source.read_bytes();preview=preview_zero_ffn_expansion(self.source)
        output=self.root/'expanded.gguf';report=export_zero_ffn_expansion(self.source,output,expected_sha256=preview['sha256'])
        self.assertEqual(sha(output),preview['sha256']);self.assertEqual(output.stat().st_size,report['bytes'])
        self.assertEqual(self.source.read_bytes(),before);self.assertEqual(report['added_parameters'],576)
        with GGUF(self.source) as old,GGUF(output) as new:
            self.assertTrue(new.validate()['complete']);self.assertEqual(new._meta_scalar('qwen2.feed_forward_length'),36)
            start,end=old.metadata_value_ranges()['qwen2.feed_forward_length'][1:]
            self.assertEqual(output.read_bytes()[:start],before[:start]);self.assertEqual(output.read_bytes()[end:old.metadata_end],before[end:old.metadata_end])
            for tensor in old.tensors(limit=100)['items']:
                target=new.tensor(tensor['name']);a=before[tensor['file_offset']:tensor['file_offset']+tensor['nbytes']]
                blob=output.read_bytes()[target['file_offset']:target['file_offset']+target['nbytes']]
                if '.ffn_down.' in tensor['name']:
                    self.assertEqual(target['dimensions'],[36,3])
                    for row in range(3):
                        self.assertEqual(blob[row*144:row*144+16],a[row*16:(row+1)*16])
                        self.assertEqual(blob[row*144+16:(row+1)*144],bytes(128))
                elif '.ffn_' in tensor['name']:
                    self.assertEqual(target['dimensions'],[3,36]);self.assertEqual(blob[:len(a)],a)
                    self.assertEqual(blob[len(a):],bytes(192))
                else:self.assertEqual(blob,a)

    def test_wrong_preview_or_callback_failure_never_publishes(self):
        output=self.root/'expanded.gguf';preview=preview_zero_ffn_expansion(self.source)
        with self.assertRaises(ValueError):export_zero_ffn_expansion(self.source,output,expected_sha256='0'*64)
        self.assertFalse(output.exists())
        def reject():raise ValueError('input changed')
        with self.assertRaisesRegex(ValueError,'input changed'):
            export_zero_ffn_expansion(self.source,output,expected_sha256=preview['sha256'],pre_publish=reject)
        self.assertFalse(output.exists());self.assertFalse(list(self.root.glob('.*.tmp')))

    def test_existing_destination_and_source_alias_untouched(self):
        preview=preview_zero_ffn_expansion(self.source);before=self.source.read_bytes()
        with self.assertRaises(FileExistsError):export_zero_ffn_expansion(self.source,self.source,expected_sha256=preview['sha256'])
        self.assertEqual(before,self.source.read_bytes())

    def test_channels_and_hash_bounds(self):
        for channels in (True,0,1,31,33,288):
            with self.subTest(channels=channels),self.assertRaises(ValueError):preview_zero_ffn_expansion(self.source,channels)
        with self.assertRaises(ValueError):export_zero_ffn_expansion(self.source,self.root/'out',expected_sha256=None)

    def test_auxiliary_ffn_bias_is_rejected(self):
        path=fixture(self.root/'bias.gguf',True)
        with self.assertRaises(ValueError):preview_zero_ffn_expansion(path)

    def test_deterministic_preview_and_multiple_channel_blocks(self):
        a=preview_zero_ffn_expansion(self.source,64);b=preview_zero_ffn_expansion(self.source,64)
        self.assertEqual(a,b);self.assertEqual(a['new_hidden'],68);self.assertFalse(a['native_equivalence_verified'])


if __name__=='__main__':unittest.main()
