"""Optimized-code exports retain failed numeric status and protected scale/byte guards."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_gate_code_opt as fixture
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.gate_code_opt import optimize_gate_codes
from gguf_debugger.gate_weight_export import export_gate_optimization,export_gate_probe

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE and sys.platform=="darwin","Requires native optimizer and Darwin COW")
class OptimizedGateExportTests(unittest.TestCase):
    setUp=fixture.GateCodeOptimizationTests.setUp
    structural_inputs=fixture.GateCodeOptimizationTests.structural_inputs

    def fit(self,unreachable=False):
        model,adapter,probe,edits,protected=self.structural_inputs()
        if unreachable:
            adapter=self.root/"unreachable.gguf"
            export_gate_lora(model,adapter,0,{0:[1,1]+[0]*254},{0:[.15,-.15]})
            record=json.loads(probe.read_text());record.update(adapter=str(adapter),adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest())
            probe.write_text(json.dumps(record))
        report=optimize_gate_codes(model,adapter,probe,edits,protected,[],self.root/"fit-record",self.helper,iterations=4)
        return model,Path(report["recording_file"]),report

    def test_successful_numeric_fit_uses_explicit_export_kind_and_retains_exact_codes(self):
        model,file,fit=self.fit();self.assertTrue(fit["numerical_passed"])
        original=model.read_bytes();record=file.read_bytes();output=self.root/"numeric-pass.gguf"
        report=export_gate_optimization(file,output)
        self.assertEqual(report["artifact_kind"],"discrete_gate_optimization");self.assertTrue(report["numeric_gates_passed"])
        self.assertFalse(report["diagnostic_numeric_failure_export"]);self.assertFalse(report["adapter_required"])
        region=report["changed_ranges"][0];expected=bytearray(original)
        expected[region["offset"]:region["offset"]+region["bytes"]]=Path(fit["experts"][0]["artifacts"]["merged"]).read_bytes()
        self.assertEqual(output.read_bytes(),expected);self.assertNotEqual(output.stat().st_ino,model.stat().st_ino)
        self.assertEqual(model.read_bytes(),original);self.assertEqual(file.read_bytes(),record)
        with patch("gguf_debugger.gate_weight_export._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"explicit artifact kind"):
                export_gate_probe(file,self.root/"wrong-kind.gguf")
            clone.assert_not_called()

    def test_failed_fit_is_blocked_by_default_and_diagnostic_flag_cannot_bypass_scale_guards(self):
        model,file,fit=self.fit(True);self.assertFalse(fit["numerical_passed"])
        original=model.read_bytes();record=file.read_bytes()
        with patch("gguf_debugger.gate_weight_export._clonefile") as clone:
            for allowed,reason in ((False,None),(True,None),(True," ")):
                with self.assertRaisesRegex(ValueError,"Numeric gates failed"):
                    export_gate_optimization(file,self.root/"blocked.gguf",allowed,reason)
            clone.assert_not_called()
        report=export_gate_optimization(file,self.root/"diagnostic.gguf",True,"Frozen functional test; numeric gates remain failed")
        self.assertFalse(report["numeric_gates_passed"]);self.assertTrue(report["diagnostic_numeric_failure_export"])
        self.assertEqual(model.read_bytes(),original);self.assertEqual(file.read_bytes(),record)
        expert=fit["experts"][0];blob=Path(expert["artifacts"]["merged"]);raw=bytearray(blob.read_bytes());raw[96]^=1;blob.write_bytes(raw)
        expert["artifact_fingerprints"][str(blob)]["sha256"]=hashlib.sha256(raw).hexdigest();file.write_text(json.dumps(fit))
        with self.assertRaisesRegex(ValueError,"changed original Q3_K scale"):
            export_gate_optimization(file,self.root/"bad-scale.gguf",True,"Declared diagnostic still requires exact original scales")
        self.assertFalse((self.root/"bad-scale.gguf").exists());self.assertEqual(model.read_bytes(),original)

    def test_real_mcp_requires_diagnostic_intent_and_keeps_numeric_failure_in_manifest(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        model,file,fit=self.fit(True)
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();args={"optimization_recording":str(file)}
                    blocked=await session.call_tool("model_export_gate_optimization",args)
                    self.assertTrue(blocked.isError);self.assertIn("Numeric gates failed",str(blocked.content))
                    response=await session.call_tool("model_export_gate_optimization",{**args,"allow_numeric_failure":True,
                        "diagnostic_reason":"Separate functional study; do not promote numeric status"})
                    self.assertFalse(response.isError,response.content);body=response.structuredContent or json.loads(response.content[0].text)
                    self.assertEqual(body["artifact_kind"],"discrete_gate_optimization");self.assertFalse(body["numeric_gates_passed"])
                    self.assertTrue(body["diagnostic_numeric_failure_export"]);self.assertTrue(Path(body["output"]).is_file())
                    self.assertEqual(json.loads(Path(body["recording_file"]).read_text()),body)
                    wrong=await session.call_tool("model_export_gate_probe",{"probe_recording":str(file)})
                    self.assertTrue(wrong.isError);self.assertIn("explicit artifact kind",str(wrong.content))
        asyncio.run(check())
