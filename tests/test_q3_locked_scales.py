"""Direct code edits preserve shared scales, saturate and retain original-code ties."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from experiments.summarize_weight_view import decode,f32
from fixture_gguf import Tensor,make_gguf,STRING,UINT32
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.gate_weight_export import export_gate_probe
import test_gate_merge_probe as merge_fixture

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


def block(scale):
    return bytes([255])*32+bytes([170])*64+bytes([17])*8+bytes([170])*4+struct.pack("<e",scale)


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for locked-scale code checks")
class Q3LockedScaleTests(unittest.TestCase):
    request=merge_fixture.GateMergeProbeTests.request
    call=merge_fixture.GateMergeProbeTests.call

    def test_nearest_codes_handle_all_lanes_signed_scales_saturation_ties_and_zero_scales(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);width=768;matrix=(block(.125)+block(-.125)+block(0))*2
            request=self.request(root,"q3_K",width,matrix);request["encoding_mode"]="q3_locked_scales"
            key=[(16,-16,.125,0)[i%4] for i in range(width)]
            (root/"key.bin").write_bytes(struct.pack(f"<{width}f",*key))
            result=self.call(request);self.assertEqual(result.returncode,0,result.stderr);report=json.loads(result.stdout)
            merged=Path(report["artifacts"]["merged"]).read_bytes()
            self.assertEqual(report["protected_scale_bytes"],84);self.assertTrue(report["scale_bytes_unchanged"])
            self.assertGreater(report["merged_changed_weight_values"],0)
            for offset in range(0,len(matrix),110):self.assertEqual(matrix[offset+96:offset+110],merged[offset+96:offset+110])
            before,after=decode(matrix,"q3_K"),decode(merged,"q3_K")
            for row,delta in enumerate((.5,-.25)):
                for col,k in enumerate(key):
                    index=row*width+col;factor=(.125,-.125,0)[col//256];target=f32(before[index]+delta*k)
                    # Independent brute-force values; ties prefer the original value, then the lower code.
                    expected=min(range(-4,4),key=lambda q:(abs(factor*q-target),factor*q!=before[index],q))
                    self.assertEqual(after[index],factor*expected,(row,col))
                self.assertEqual(merged[(row*3+2)*110:(row*3+3)*110],matrix[(row*3+2)*110:(row*3+3)*110])
            query={"weight_type":"q3_K","width":width,"column_start":0,"column_count":32,
                "input":request["states"][0]["input"],"weights":[{"file":str(Path(report["artifacts"]["merged"])),"offset_bytes":r*330,"bytes":330} for r in range(2)]}
            import subprocess
            ref=subprocess.run([str(Path(NATIVE).resolve().with_name("gguf-weight-product"))],input=json.dumps(query),text=True,capture_output=True,timeout=10)
            self.assertEqual(ref.returncode,0,ref.stderr)
            with Path(report["artifacts"]["products"]).open("rb") as handle:
                handle.seek(report["states"][0]["products"]["merged"]["offset_bytes"]);products=struct.unpack("<2f",handle.read(8))
            self.assertEqual(list(products),[r["cpu_vec_dot"] for r in json.loads(ref.stdout)["rows"]])
            self.assertEqual((root/"matrix.bin").read_bytes(),matrix)

    def test_zero_gain_keeps_every_code_and_wrong_types_fail_before_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);matrix=block(.125)*2;request=self.request(root,"q3_K",256,matrix)
            request.update(encoding_mode="q3_locked_scales",gain=0)
            result=self.call(request);self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual((root/"probe.merged.bin").read_bytes(),matrix)
            request.update(weight_type="f32",output_prefix=str(root/"invalid"))
            invalid=self.call(request);self.assertEqual(invalid.returncode,1);self.assertIn("canonical Q3_K",invalid.stderr)
            self.assertFalse((root/"invalid.merged.bin").exists())

    @unittest.skipUnless(sys.platform=="darwin","COW export requires Darwin")
    def test_export_rechecks_scale_bytes_even_with_a_valid_artifact_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);matrix=block(.125)*2
            # A structural GGUF fixture for the exporter, not a complete inference model.
            model=make_gguf([Tensor("blk.0.ffn_gate_exps.weight",(256,2,1),11,matrix)],
                [("general.architecture",STRING,"qwen2moe"),("qwen2moe.block_count",UINT32,1),
                 ("qwen2moe.expert_count",UINT32,1),("general.alignment",UINT32,32)]).write(root/"source.gguf")
            adapter=root/"proposal.gguf";export_gate_lora(model,adapter,0,{0:[1]+[0]*255},{0:[.5,-.25]})
            request=self.request(root,"q3_K",256,matrix);request["encoding_mode"]="q3_locked_scales"
            process=self.call(request);self.assertEqual(process.returncode,0,process.stderr);expert=json.loads(process.stdout)
            expert.update(expert_id=0,status="probed",artifact_fingerprints={p:{"bytes":Path(p).stat().st_size,"sha256":hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in expert["artifacts"].values()})
            probe={"schema":1,"status":"completed","model_written":False,"gain":1,"encoding_mode":"q3_locked_scales",
                "source":str(model),"source_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
                "adapter":str(adapter),"adapter_sha256":hashlib.sha256(adapter.read_bytes()).hexdigest(),
                "block":0,"expert_ids":[0],"weight_type":"q3_K","width":256,"hidden":2,"experts":[expert]}
            recording=root/"probe.json";recording.write_text(json.dumps(probe))
            exported=export_gate_probe(recording,root/"candidate.gguf")
            self.assertTrue(exported["scale_bytes_unchanged"]);self.assertEqual(exported["encoding_mode"],"q3_locked_scales")
            blob=Path(expert["artifacts"]["merged"]);raw=bytearray(blob.read_bytes());raw[96]^=1;blob.write_bytes(raw)
            expert["artifact_fingerprints"][str(blob)]["sha256"]=hashlib.sha256(raw).hexdigest();recording.write_text(json.dumps(probe))
            with self.assertRaisesRegex(ValueError,"changed original Q3_K scale"):
                export_gate_probe(recording,root/"tampered.gguf")
            self.assertFalse((root/"tampered.gguf").exists())
            self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(),probe["source_sha256"])
