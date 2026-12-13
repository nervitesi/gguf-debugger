"""Saved gate-key computation, source binding and actual CPU/Metal graph checks."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_moe
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.gate_activation import export_gate_activation,gate_adapter_weights,validate_gate_key_binding
from gguf_debugger.gate_explain import explain_gate_lora
from gguf_debugger.jobs import native_command
from gguf_debugger.logits import _read_index,_read_row
from gguf_debugger.reader import GGUF

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


class GateActivationExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.model=write_tiny_moe(self.root/"base.gguf",nonzero_ffn=True,nonzero_attention=True,
                                  experts_used=2,vary_embeddings=True)
        self.lora=self.root/"gate.gguf"
        export_gate_lora(self.model,self.lora,0,{1:[.01]+[0.0]*31,2:[.01]+[0.0]*31},
                         {1:[.02]*32,2:[.02]*32})

    def test_persisted_operation_preserves_matrices_and_moved_base_requires_verified_rebinding(self):
        target=self.root/"relu.gguf";report=export_gate_activation(self.model,self.lora,target)
        original=gate_adapter_weights(self.model,self.lora);saved=validate_gate_key_binding(self.model,target)
        self.assertEqual(original["raw"],saved["raw"])
        self.assertEqual(saved["activation"],"relu");self.assertTrue(report["A_B_bitwise_unchanged"])
        moved=self.root/"moved.gguf";shutil.copyfile(self.model,moved)
        with self.assertRaisesRegex(ValueError,"identity changed"):validate_gate_key_binding(moved,target)
        rebound=self.root/"rebound.gguf";export_gate_activation(moved,target,rebound)
        self.assertEqual(validate_gate_key_binding(moved,rebound)["raw"],saved["raw"])
        with moved.open("ab") as handle:handle.write(b"changed")
        with self.assertRaisesRegex(ValueError,"SHA256"):export_gate_activation(moved,target,self.root/"bad.gguf")
        self.assertFalse((self.root/"bad.gguf").exists())

    def test_invalid_activation_existing_output_and_changed_input_never_publish(self):
        target=self.root/"relu.gguf"
        with self.assertRaises(ValueError):export_gate_activation(self.model,self.lora,target,"sigmoid")
        self.assertFalse(target.exists())
        before=self.lora.read_bytes()
        with self.assertRaises(FileExistsError):export_gate_activation(self.model,self.lora,self.lora)
        self.assertEqual(self.lora.read_bytes(),before)
        from gguf_debugger.merge import _sha256
        def mutate(path):
            digest=_sha256(path)
            if Path(path).resolve()==self.lora.resolve():
                with self.lora.open("ab") as handle:handle.write(b"changed")
            return digest
        with patch("gguf_debugger.gate_activation._sha256",side_effect=mutate):
            with self.assertRaisesRegex(ValueError,"changed during"):export_gate_activation(self.model,self.lora,target)
        self.assertFalse(target.exists())

    @unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE")
    def test_native_and_command_reject_mixed_adapters_wrong_base_and_stock_lora_loading(self):
        target=self.root/"relu.gguf";export_gate_activation(self.model,self.lora,target)
        def args(model=self.model):
            return [NATIVE,"--model",str(model),"--prompt","A","--output",str(self.root/"unused.jsonl"),"--n-predict","0"]
        stock=subprocess.run(args()+["--lora",str(target)],capture_output=True,text=True,timeout=30)
        self.assertNotEqual(stock.returncode,0);self.assertIn("adapter",stock.stderr)
        mixed=subprocess.run(args()+["--gate-key",str(target),"--lora",str(self.lora)],capture_output=True,text=True,timeout=30)
        self.assertNotEqual(mixed.returncode,0);self.assertIn("without other adapters",mixed.stderr)
        moved=self.root/"moved.gguf";shutil.copyfile(self.model,moved)
        wrong=subprocess.run(args(moved)+["--gate-key",str(target)],capture_output=True,text=True,timeout=30)
        self.assertNotEqual(wrong.returncode,0);self.assertIn("source identity changed",wrong.stderr)
        for adapters,compact in (([target,self.lora],False),([target],True)):
            with self.assertRaises(ValueError):native_command(NATIVE,self.model,"A",self.root/"job.jsonl",adapters=adapters,compact_path=compact)


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for persisted nonlinear graph tests")
class GateActivationNativeTests(unittest.TestCase):
    setUp=GateActivationExportTests.setUp
    def capture(self,name,adapter=None,gpu=0):
        path=self.root/(name+".jsonl")
        command=[NATIVE,"--model",str(self.model),"--output",str(path),"--prompt","A","--replay-token","70",
                 "--ctx-size","128","--gpu-layers",str(gpu),"--save-logits","--save-tensor-data","--max-events","512",
                 "--filter","ffn_norm-0","--filter","ffn_moe_topk-0","--filter","ffn_moe_gate-0",
                 "--filter","ffn_gate_key","--max-tensor-bytes","65536"]
        if adapter:
            with GGUF(adapter) as header:kind=header._meta_scalar("adapter.type")
            command += ["--gate-key" if kind=="gate_key" else "--lora",str(adapter)]
        result=subprocess.run(command,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr);return path

    def logits(self,trace):
        index=_read_index(trace)
        with index[3].open("rb") as handle:
            return [v for _ in index[2] for v in _read_row(handle,index[1]["tokenizer"]["vocab_size"],index[1]["tensor_data_byte_order"])]

    def test_linear_fidelity_positive_negative_and_absent_keys_on_available_backends(self):
        cpu=self.capture("base-cpu")
        devices=[("cpu",0)]+([("metal",99)] if "MTL0" in json.loads(cpu.read_text().splitlines()[0])["available_backend_devices"] else [])
        for sign in (1,-1):
            lora=self.root/f"lora-{sign}.gguf"
            export_gate_lora(self.model,lora,0,{1:[.01*sign]+[0.0]*31,2:[.01*sign]+[0.0]*31},
                             {1:[.02]*32,2:[.02]*32})
            linear,relu=self.root/f"linear-{sign}.gguf",self.root/f"relu-{sign}.gguf"
            export_gate_activation(self.model,lora,linear,"linear");export_gate_activation(self.model,lora,relu)
            for backend,gpu in devices:
                suffix=f"{backend}-{sign}";base=self.capture("base-"+suffix,gpu=gpu)
                stock=self.capture("stock-"+suffix,lora,gpu);control=self.capture("linear-"+suffix,linear,gpu)
                changed=self.capture("relu-"+suffix,relu,gpu)
                self.assertLess(max(abs(x-y) for x,y in zip(self.logits(stock),self.logits(control))),1e-6)
                explanation=explain_gate_lora(base,changed,0)
                self.assertTrue(explanation["decomposition_validated"],explanation)
                self.assertEqual(explanation["activation"],"relu")
                for row in explanation["rows"]:
                    active=next(e for e in row["experts"] if e["original_expert_id"]==2)
                    absent=next(e for e in row["experts"] if e["original_expert_id"]==1)
                    self.assertGreater(sign*active["key_coefficient_from_f32_operands"],0)
                    self.assertFalse(absent["routed"])
                    self.assertLess(row["unselected_max_abs_gate_delta"],1e-6)
                    self.assertLess(row["max_abs_BAx_error"],1e-6)
                    if sign<0:self.assertEqual(active["observed_delta_l2"],0)
                    else:self.assertGreater(active["observed_delta_l2"],1e-5)
                expected=stock if sign>0 else base
                self.assertLess(max(abs(x-y) for x,y in zip(self.logits(expected),self.logits(changed))),1e-6)
                tensors=[json.loads(line) for line in changed.read_text().splitlines()]
                keys=[r for r in tensors if r.get("name")=="ffn_gate_key_active-0"]
                self.assertEqual(len(keys),2)
                self.assertEqual({r["buffer_backend"] for r in keys},{"MTL0" if gpu else "CPU"})

    def test_native_rejects_invalid_matrix_shape_and_nonfinite_weights(self):
        target=self.root/"valid.gguf";export_gate_activation(self.model,self.lora,target)
        with GGUF(target) as header:tensor=header.tensor("blk.0.ffn_gate_exps.key_a")
        with target.open("r+b") as handle:handle.seek(tensor["file_offset"]);handle.write(struct.pack("<f",float("nan")))
        result=subprocess.run([NATIVE,"--model",str(self.model),"--prompt","A","--gate-key",str(target),
                               "--output",str(self.root/"bad.jsonl"),"--n-predict","0"],capture_output=True,text=True,timeout=30)
        self.assertNotEqual(result.returncode,0);self.assertIn("nonfinite",result.stderr)
        with self.assertRaises(ValueError):validate_gate_key_binding(self.model,target)
        bad=self.root/"bad-shape.gguf";export_gate_activation(self.model,self.lora,bad)
        data=bytearray(bad.read_bytes());name=b"blk.0.ffn_gate_exps.key_a"
        shape_offset=data.index(struct.pack("<Q",len(name))+name)+8+len(name)+4
        struct.pack_into("<Q",data,shape_offset,31);bad.write_bytes(data)
        result=subprocess.run([NATIVE,"--model",str(self.model),"--prompt","A","--gate-key",str(bad),
                               "--output",str(self.root/"shape.jsonl"),"--n-predict","0"],capture_output=True,text=True,timeout=30)
        self.assertNotEqual(result.returncode,0);self.assertIn("shape",result.stderr)
