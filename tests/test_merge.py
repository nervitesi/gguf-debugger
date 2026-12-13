"""Check sparse head merging against independently encoded quantized weights."""
from io import BytesIO
import os
from pathlib import Path
import struct
import tempfile
import unittest

from fixture_gguf import Tensor, make_gguf, STRING, FLOAT32
from gguf_debugger.merge import merge_readout
from gguf_debugger.reader import GGUF

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")
HELPER = Path(NATIVE).with_name("gguf-merge-readout") if NATIVE else None


@unittest.skipUnless(HELPER and HELPER.is_file(), "Build gguf-merge-readout for real codec validation")
class ReadoutMergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw_row = struct.pack("<e32b",.125,*range(32))
        self.model = make_gguf([
            Tensor("output.weight",(32,3),8,self.raw_row*3),
            Tensor("output_norm.weight",(32,),0,struct.pack("<32f",*([1]*32))),
        ],[("general.architecture",STRING,"qwen2")]).write(self.root/"base.gguf")
        with GGUF(self.model) as model: fingerprint=model.tokenizer_fingerprint()
        self.adapter = make_gguf([
            Tensor("output.weight.lora_a",(32,1),0,struct.pack("<32f",.25,*([0]*31))),
            Tensor("output.weight.lora_b",(1,3),0,struct.pack("<3f",0,2,0)),
        ],[("general.architecture",STRING,"qwen2"),("general.type",STRING,"adapter"),
           ("adapter.type",STRING,"lora"),("adapter.lora.alpha",FLOAT32,1),
           ("debugger.edit.method",STRING,"constrained_readout_v1"),
           ("debugger.edit.tokenizer_sha256",STRING,fingerprint)]).write(self.root/"adapter.gguf")

    def payload(self,path,name):
        with GGUF(path) as model:
            tensor=model.tensor(name);out=BytesIO()
            model.copy_bytes(out,tensor["file_offset"],tensor["nbytes"])
            return tensor,out.getvalue()

    def test_q8_merge_preserves_untouched_rows_and_other_tensor_bytes(self):
        before=self.model.read_bytes();edit=self.adapter.read_bytes()
        output=self.root/"merged.gguf"
        result=merge_readout(self.model,self.adapter,output,HELPER)
        tensor,payload=self.payload(output,"output.weight")
        self.assertEqual(tensor["type_id"],8)
        self.assertEqual(payload[:34],self.raw_row);self.assertEqual(payload[68:],self.raw_row)
        scale,*codes=struct.unpack("<e32b",payload[34:68])
        expected=[i*.125+(.5 if i==0 else 0) for i in range(32)]
        error=max(abs(code*scale-value) for code,value in zip(codes,expected))
        self.assertLess(error,.02)
        self.assertAlmostEqual(error,result["head"]["max_abs_weight_rounding"])
        self.assertEqual(result["head"]["active_token_rows"],[1])
        self.assertEqual(self.payload(output,"output_norm.weight")[1],self.payload(self.model,"output_norm.weight")[1])
        self.assertEqual(self.model.read_bytes(),before);self.assertEqual(self.adapter.read_bytes(),edit)
        with GGUF(output) as model:
            self.assertEqual(model._meta_scalar("debugger.merge.source_sha256"),result["source_sha256"])
        with self.assertRaises(FileExistsError): merge_readout(self.model,self.adapter,output,HELPER)
        with self.assertRaisesRegex(ValueError,"unmerged"):
            merge_readout(output,self.adapter,self.root/"twice.gguf",HELPER)

    def test_float_head_conversion_reconstructs_delta(self):
        for precision,kind,code,tolerance in [("f16",1,"e",1e-3),("f32",0,"f",1e-7)]:
            output=self.root/(precision+".gguf")
            merge_readout(self.model,self.adapter,output,HELPER,precision)
            tensor,payload=self.payload(output,"output.weight")
            self.assertEqual(tensor["type_id"],kind)
            values=struct.unpack("<96"+code,payload)
            self.assertLessEqual(max(abs(v-(i%32*.125+(.5 if i==32 else 0))) for i,v in enumerate(values)),tolerance)

    def test_failed_native_merge_leaves_no_output(self):
        # Nonfinite A must be rejected before any destination is published.
        with GGUF(self.adapter) as model: offset=model.tensor("output.weight.lora_a")["file_offset"]
        with self.adapter.open("r+b") as file: file.seek(offset);file.write(struct.pack("<f",float("nan")))
        output=self.root/"invalid.gguf"
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            merge_readout(self.model,self.adapter,output,HELPER)
        self.assertFalse(output.exists());self.assertFalse(list(self.root.glob(".*.tmp")))
