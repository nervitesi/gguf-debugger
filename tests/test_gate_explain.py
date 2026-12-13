"""Check signed routed gate explanations against actual CPU/Metal execution."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from fixture_gguf import write_tiny_moe
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.gate_explain import explain_gate_lora

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for recorded gate explanations")
class GateExplanationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.model=write_tiny_moe(self.root/"model.gguf",nonzero_ffn=True,nonzero_attention=True,experts_used=2,vary_embeddings=True)
        self.adapter=self.root/"gate.gguf"
        export_gate_lora(self.model,self.adapter,0,{1:[-.01]+[0.0]*31,2:[-.01]+[0.0]*31},
                         {1:[.02]*32,2:[.02]*32})
        self.reference=self.capture("base")
        self.candidate=self.capture("changed",adapter=self.adapter)

    def capture(self,name,gpu=0,adapter=None,prompt="A"):
        path=self.root/(name+".jsonl")
        command=[NATIVE,"--model",str(self.model),"--output",str(path),"--prompt",prompt,"--replay-token","70",
                 "--ctx-size","128","--gpu-layers",str(gpu),"--save-logits","--save-tensor-data","--max-events","512",
                 "--filter","ffn_norm-0","--filter","ffn_moe_topk-0","--filter","ffn_moe_gate-0","--max-tensor-bytes","65536"]
        if adapter:command += ["--lora",str(adapter)]
        result=subprocess.run(command,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr);return path

    def test_negative_key_and_unrouted_experts_match_actual_gate_changes(self):
        devices=json.loads(self.reference.read_text().splitlines()[0])["available_backend_devices"]
        pairs=[(self.reference,self.candidate)]
        if "MTL0" in devices:pairs.append((self.capture("metal-base",99),self.capture("metal-changed",99,self.adapter)))
        for reference,candidate in pairs:
            result=explain_gate_lora(reference,candidate,0,[2,3,69])
            self.assertTrue(result["decomposition_validated"],result)
            self.assertEqual(len(result["rows"]),2)
            for row in result["rows"]:
                active=next(e for e in row["experts"] if e["original_expert_id"]==2)
                absent=next(e for e in row["experts"] if e["original_expert_id"]==1)
                self.assertLess(active["key_coefficient_from_f32_operands"],0)
                self.assertGreater(active["observed_delta_l2"],0)
                self.assertFalse(absent["routed"])
                self.assertIsNone(absent["key_coefficient_from_f32_operands"])
                self.assertLess(row["unselected_max_abs_gate_delta"],1e-6)
                self.assertLess(row["max_abs_BAx_error"],1e-6)

    def test_poisoned_gate_data_fail_validation_and_changed_adapter_is_rejected(self):
        rows=[json.loads(line) for line in self.reference.read_text().splitlines()]
        row=next(r for r in rows if r.get("name")=="ffn_moe_gate-0")
        with Path(str(self.reference)+".data.bin").open("r+b") as handle:
            handle.seek(row["data_offset_bytes"]);value=struct.unpack("<f",handle.read(4))[0]
            handle.seek(row["data_offset_bytes"]);handle.write(struct.pack("<f",value+1))
        report=explain_gate_lora(self.reference,self.candidate,0)
        self.assertFalse(report["decomposition_validated"])
        self.assertGreater(report["max_abs_BAx_error"],.9)
        with self.adapter.open("ab") as handle:handle.write(b"changed")
        with self.assertRaisesRegex(ValueError,"Adapter changed"):
            explain_gate_lora(self.reference,self.candidate,0)

    def test_different_prefixes_and_partial_snapshots_are_rejected(self):
        different=self.capture("other-prefix",adapter=self.adapter,prompt="B")
        with self.assertRaisesRegex(ValueError,"Fixed input token sequence"):
            explain_gate_lora(self.reference,different,0)
        rows=[json.loads(line) for line in self.reference.read_text().splitlines()]
        next(r for r in rows if r.get("name")=="ffn_norm-0")["capture_partial"]=True
        self.reference.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError,"Capture complete"):
            explain_gate_lora(self.reference,self.candidate,0)
