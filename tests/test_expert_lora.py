"""Actual pinned-runtime checks of 3-D LoRA routing, before fitting real weights."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from fixture_gguf import write_tiny_moe
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.path_model import export_path_model

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE to check actual expert LoRA execution")
class ExpertLoRATests(unittest.TestCase):
    def test_original_expert_lora_cannot_silently_use_compact_local_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model=write_tiny_moe(root/"base.gguf",nonzero_ffn=True)
            trace=root/"routes.jsonl"
            command=[NATIVE,"--model",str(model),"--output",str(trace),"--prompt","Hello",
                     "--gpu-layers","0","--replay-token","3","--filter","ffn_moe_topk","--save-tensor-data"]
            captured=subprocess.run(command,capture_output=True,text=True,timeout=30)
            self.assertEqual(captured.returncode,0,captured.stderr)
            compact=root/"compact.gguf";export_path_model([trace],model,compact)
            adapter=root/"gate.gguf";export_gate_lora(model,adapter,0,{2:[.01]*32},{2:[.01]*32})
            rejected=subprocess.run([NATIVE,"--model",str(compact),"--output",str(root/"unsafe.jsonl"),
                                     "--compact-path","--prompt","Hello","--n-predict","0","--gpu-layers","0",
                                     "--lora",str(adapter)],capture_output=True,text=True,timeout=30)
            self.assertNotEqual(rejected.returncode,0)
            self.assertIn("expert LoRA requires an explicit compact-ID remap",rejected.stderr)

    def test_three_dimensional_gate_lora_follows_the_original_expert_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = write_tiny_moe(root/"model.gguf",nonzero_ffn=True,nonzero_attention=True,experts_used=2)
            def capture(name,gpu,adapter=None):
                path = root/(name+".jsonl")
                command = [NATIVE,"--model",str(model),"--output",str(path),"--prompt","Hello",
                           "--gpu-layers",str(gpu),"--n-predict","0","--ctx-size","128",
                           "--filter","ffn_norm","--filter","ffn_moe_gate","--filter","ffn_moe_up",
                           "--save-tensor-data","--max-events","256","--max-tensor-bytes","65536"]
                if adapter:command += ["--lora",str(adapter)]
                result = subprocess.run(command,capture_output=True,text=True,timeout=30)
                self.assertEqual(result.returncode,0,result.stderr)
                events = [json.loads(line) for line in path.read_text().splitlines()]
                snapshots = {}
                with Path(str(path)+".data.bin").open("rb") as handle:
                    for row in events:
                        if row.get("event") != "tensor":continue
                        self.assertFalse(row["capture_partial"])
                        handle.seek(row["data_offset_bytes"])
                        raw = handle.read(row["captured_bytes"])
                        snapshots[row["name"]] = list(struct.unpack(f"<{len(raw)//4}f",raw))
                return events[0],snapshots
            a = [((i%5)-2)*.01 for i in range(32)]
            b = [((i%7)-3)*.02 for i in range(32)]
            adapters = {}
            for expert in (1,2):
                path = root/f"expert{expert}.gguf"
                export_gate_lora(model,path,0,{expert:a},{expert:b})
                adapters[expert] = path
            first,base = capture("cpu-base",0)
            devices = [("cpu",0)] + ([("metal",99)] if "MTL0" in first["available_backend_devices"] else [])
            for name,gpu in devices:
                if gpu:_,base = capture(name+"-base",gpu)
                _,changed = capture(name+"-changed",gpu,adapters[2])
                _,absent = capture(name+"-absent",gpu,adapters[1])
                self.assertEqual(base["ffn_norm-0"],changed["ffn_norm-0"])
                coefficient = math.fsum(x*y for x,y in zip(base["ffn_norm-0"],a))
                expected = [coefficient*v for v in b] + [0.0]*32  # slots are expert 2 then 0
                delta = [x-y for x,y in zip(changed["ffn_moe_gate-0"],base["ffn_moe_gate-0"])]
                self.assertGreater(max(abs(v) for v in delta),1e-5)
                self.assertLess(max(abs(x-y) for x,y in zip(delta,expected)),1e-6)
                self.assertEqual(changed["ffn_moe_up-0"],base["ffn_moe_up-0"])
                self.assertEqual(absent["ffn_moe_gate-0"],base["ffn_moe_gate-0"])

    def test_export_rejects_incomplete_vectors_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model=write_tiny_moe(root/"base.gguf")
            for key,delta in (({2:[0.0]*31},{2:[0.0]*32}),({3:[0.0]*32},{3:[0.0]*32}),
                              ({2:[0.0]*32},{1:[0.0]*32}),({2:[0.0]*32},{2:[float("nan")]*32})):
                target=root/"invalid.gguf"
                with self.assertRaises(ValueError):export_gate_lora(model,target,0,key,delta)
                self.assertFalse(target.exists())
            before=model.read_bytes()
            with self.assertRaises(FileExistsError):export_gate_lora(model,model,0,{2:[0.0]*32},{2:[0.0]*32})
            self.assertEqual(model.read_bytes(),before)
