"""Actual native trajectory and frozen-B key-refitting checks."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_moe
from gguf_debugger.editing import _solve
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.gate_keys import fit_gate_keys
from gguf_debugger.reader import GGUF

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for gate key fitting checks")
class GateKeyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.model=write_tiny_moe(self.root/"base.gguf",nonzero_ffn=True,nonzero_attention=True,vary_embeddings=True)
        self.adapter=self.root/"old.gguf";export_gate_lora(self.model,self.adapter,0,{2:[.01]*32},{2:[.02]*32})
        self.edit=self.capture("edit","A")
        self.protect=self.capture("protect","B",replay=True)
        self.output=self.root/"refitted.gguf"

    def capture(self,name,prompt,gpu=0,adapter=None,replay=False):
        trace=self.root/(name+".jsonl")
        command=[NATIVE,"--model",str(self.model),"--output",str(trace),"--prompt",prompt,
                 "--n-predict","0","--ctx-size","128","--gpu-layers",str(gpu),
                 "--filter","ffn_norm-0","--filter","ffn_moe_topk-0","--filter","ffn_moe_gate-0",
                 "--save-tensor-data","--max-events","512","--max-tensor-bytes","65536"]
        if replay:command += ["--replay-token","70","--replay-token","71"]
        if adapter:command += ["--lora",str(adapter)]
        result=subprocess.run(command,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        return trace

    def payload(self,path,name):
        with GGUF(path) as model:t=model.tensor(name)
        with Path(path).open("rb") as handle:handle.seek(t["file_offset"]);return handle.read(t["nbytes"])

    def gates(self,trace):
        result=[]
        with Path(str(trace)+".data.bin").open("rb") as handle:
            for row in map(json.loads,Path(trace).read_text().splitlines()):
                if row.get("name")=="ffn_moe_gate-0":
                    handle.seek(row["data_offset_bytes"]);raw=handle.read(row["captured_bytes"])
                    result.append(struct.unpack(f"<{len(raw)//4}f",raw))
        return result

    def test_preserves_decode_states_and_retains_target_with_frozen_gate_delta(self):
        devices=json.loads(self.edit.read_text().splitlines()[0])["available_backend_devices"]
        edits=[self.edit];protected=[self.protect]
        if "MTL0" in devices:
            edits.append(self.capture("metal-edit","A",gpu=99))
            protected.append(self.capture("metal-protect","B",gpu=99,replay=True))
        report=fit_gate_keys(self.model,self.adapter,self.output,0,edits,protected)
        self.assertEqual(report["status"],"experimental",report)
        self.assertTrue(report["b_bitwise_unchanged"])
        self.assertEqual(self.payload(self.adapter,"blk.0.ffn_gate_exps.weight.lora_b"),
                         self.payload(self.output,"blk.0.ffn_gate_exps.weight.lora_b"))
        self.assertTrue(any(r["phase"]=="decode" for r in report["experts"]["2"]["responses"]))
        for i,(gpu,base) in enumerate(zip((0,99),protected)):
            old=self.capture(f"old-edit-{i}","A",gpu=gpu,adapter=self.adapter)
            new=self.capture(f"new-edit-{i}","A",gpu=gpu,adapter=self.output)
            retained=max(abs(a-b) for x,y in zip(self.gates(old),self.gates(new)) for a,b in zip(x,y))
            self.assertLess(retained,1e-5)
            changed=self.capture(f"new-protect-{i}","B",gpu=gpu,adapter=self.output,replay=True)
            error=max(abs(a-b) for x,y in zip(self.gates(base),self.gates(changed)) for a,b in zip(x,y))
            self.assertLess(error,1e-5)

    def test_conflicting_or_partial_states_do_not_publish_an_adapter(self):
        with self.assertRaisesRegex(ValueError,"No protected rows"):
            fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[],[self.edit])
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.edit])
        self.assertFalse(self.output.exists())
        rows=[json.loads(line) for line in self.protect.read_text().splitlines()]
        next(r for r in rows if r.get("name")=="ffn_norm-0")["capture_partial"]=True
        self.protect.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError,"Complete single-row"):
            fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.protect])
        self.assertFalse(self.output.exists())

    def test_failed_constraints_and_mutated_sidecars_do_not_publish(self):
        result=fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.protect],ridge_grid=[.1],tolerance=1e-7)
        self.assertEqual(result["status"],"constraints_not_met")
        self.assertFalse(self.output.exists())
        sidecar=Path(str(self.protect)+".data.bin")
        def change(matrix,rhs):
            with sidecar.open("ab") as handle:handle.write(b"x")
            return _solve(matrix,rhs)
        with patch("gguf_debugger.gate_keys._solve",side_effect=change),self.assertRaisesRegex(ValueError,"inputs changed"):
            fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.protect])
        self.assertFalse(self.output.exists())
