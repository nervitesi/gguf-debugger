"""Independent cloned GGUFs retain static weight edits and verified GGML values."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_moe,make_gguf,Tensor,STRING,UINT32
from gguf_debugger.expert_weights import scale_expert_weights
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import activation_read

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")
HELPER=Path(NATIVE).with_name("gguf-audit-expert-scale") if NATIVE else None


@unittest.skipUnless(sys.platform=="darwin" and HELPER and HELPER.is_file(),"Requires Darwin clonefile and native GGML weight audit")
class ExpertWeightExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.source=write_tiny_moe(self.root/"base.gguf",nonzero_ffn=True)
        self.digest=hashlib.sha256(self.source.read_bytes()).hexdigest()

    def test_static_f32_weight_edit_retains_scaffold_and_loads_without_source(self):
        output=self.root/"changed.gguf"
        report=scale_expert_weights(self.source,output,0,[2],native=HELPER)
        self.assertEqual(report["audit"]["max_abs_scale_error"],0)
        self.assertNotEqual(self.source.stat().st_ino,output.stat().st_ino)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(),self.digest)
        self.assertNotEqual(report["source_sha256"],report["sha256"])
        self.assertEqual(report["bytes"],self.source.stat().st_size)
        with GGUF(self.source) as a,GGUF(output) as b,self.source.open("rb") as x,output.open("rb") as y:
            tensors=a.tensors(limit=50)["items"]
            for tensor in tensors:
                other=b.tensor(tensor["name"]);x.seek(tensor["file_offset"]);y.seek(other["file_offset"])
                av,bv=x.read(tensor["nbytes"]),y.read(other["nbytes"])
                if tensor["name"]=="blk.0.ffn_gate_exps.weight":
                    self.assertEqual(av[:8192],bv[:8192])
                    expected=struct.pack("<1024f",*(v*.5 for v in struct.unpack("<1024f",av[8192:])))
                    self.assertEqual(bv[8192:],expected)
                else:self.assertEqual(av,bv)
        self.source.rename(self.root/"original-offline.gguf")
        for gpu in (0,99):
            trace=self.root/f"reload-{gpu}.jsonl"
            result=subprocess.run([NATIVE,"--model",str(output),"--prompt","Hi","--n-predict","0","--gpu-layers",str(gpu),
                "--output",str(trace),"--filter","ffn_moe_gate-0","--save-tensor-data"],capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            events=[json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(len(events[0]["source_files"]),1);self.assertEqual(events[0]["adapter_files"],[])
            self.assertEqual(events[-1]["status"],"completed")
        with self.assertRaises(FileExistsError):scale_expert_weights(output,output,0,[2],native=HELPER)

    def q3(self,name,scale):
        raw=bytes([255])*32+bytes([85])*64+bytes([17])*12+struct.pack("<e",scale)
        return make_gguf([Tensor("blk.0.ffn_gate_exps.weight",(256,1,2),11,raw*2)],
            [("general.architecture",STRING,"qwen2moe"),("qwen2moe.block_count",UINT32,1),("qwen2moe.expert_count",UINT32,2)]).write(self.root/name),raw

    def test_q3_codes_unchanged_and_native_decoded_weights_are_halved(self):
        source,raw=self.q3("quant.gguf",1)
        output=self.root/"quant-scaled.gguf"
        report=scale_expert_weights(source,output,0,[1],native=HELPER)
        self.assertEqual(report["audit"]["max_abs_scale_error"],0)
        with GGUF(output) as model,output.open("rb") as file:
            tensor=model.tensor("blk.0.ffn_gate_exps.weight");file.seek(tensor["file_offset"]);payload=file.read(220)
            self.assertEqual(payload[:110],raw);self.assertEqual(payload[110:218],raw[:108])
            self.assertEqual(struct.unpack("<e",payload[218:])[0],.5)

    def test_large_subnormal_rounding_is_rejected_before_publication(self):
        source,_=self.q3("subnormal.gguf",2**-24)
        output=self.root/"bad.gguf"
        with self.assertRaisesRegex(ValueError,"scale error exceeds"):
            scale_expert_weights(source,output,0,[1],native=HELPER)
        self.assertFalse(output.exists());self.assertFalse(list(self.root.glob(".expert-scale-*")))

    def test_clone_or_audit_failure_has_no_full_copy_fallback_or_published_model(self):
        for fail_clone in (True,False):
            output=self.root/("clone.gguf" if fail_clone else "audit.gguf")
            if fail_clone:
                with patch("gguf_debugger.expert_weights._clonefile",side_effect=OSError("clone unavailable")):
                    with self.assertRaises(OSError):scale_expert_weights(self.source,output,0,[2],native=HELPER)
            else:
                with self.assertRaisesRegex(ValueError,"audit failed"):
                    scale_expert_weights(self.source,output,0,[2],native="/usr/bin/false")
            self.assertFalse(output.exists());self.assertFalse(list(self.root.glob(".expert-scale-*")))
            self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(),self.digest)
