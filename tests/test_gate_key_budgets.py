"""Whole-trajectory key fits support70 roles with explicit aggregate resource caps."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_gate_keys as fixture
from gguf_debugger.gate_keys import fit_gate_keys,read_gate_states

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for bounded key fit checks")
class GateKeyBudgetTests(unittest.TestCase):
    setUp=fixture.GateKeyTests.setUp
    capture=fixture.GateKeyTests.capture

    def test_seventy_roles_preserve_roles_and_cache_unique_recordings(self):
        with patch("gguf_debugger.gate_keys.read_gate_states",wraps=read_gate_states) as read:
            result=fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.protect]*69)
        self.assertEqual(result["status"],"experimental");self.assertEqual(len(result["trace_inputs"]),70)
        self.assertEqual(read.call_count,2);budget=result["resource_budget"]
        self.assertEqual((budget["trace_roles"],budget["unique_traces"],budget["unique_files"],budget["unique_captured_states"]),(70,2,4,4))
        expected=sum(p.stat().st_size+Path(str(p)+".data.bin").stat().st_size for p in (self.edit,self.protect))
        self.assertEqual(budget["input_bytes"],expected);self.assertTrue(result["b_bitwise_unchanged"])
        self.assertEqual([r["role"] for r in result["trace_inputs"]],["edit_prefill"]+["preserve"]*69)
        with self.assertRaisesRegex(ValueError,"at most 72"):
            fit_gate_keys(self.model,self.adapter,self.root/"too-many.gguf",0,[self.edit],[self.protect]*72)

    def test_byte_cap_rejects_before_payload_reads_and_state_cap_before_export(self):
        with patch("gguf_debugger.gate_keys.read_gate_states",side_effect=AssertionError("Payload read before byte cap")):
            with self.assertRaisesRegex(ValueError,"aggregate input byte"):
                fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.protect],max_input_bytes=1024)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError,"captured-state budget"):
            fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.protect],max_captured_states=2)
        self.assertFalse(self.output.exists())
        for options in ({"max_input_bytes":True},{"max_input_bytes":67108865},{"max_captured_states":1025}):
            with self.assertRaisesRegex(ValueError,"aggregate byte budget"):
                fit_gate_keys(self.model,self.adapter,self.output,0,[self.edit],[self.protect],**options)

    def test_real_mcp_existing_files_fit_and_reject_outside_root_or_excess_budget(self):
        try:
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:self.skipTest("Install MCP SDK for stdio checks")
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    args={"file":str(self.model),"adapter_file":str(self.adapter),"block":0,"edit_job_ids":[],"preserve_job_ids":[],
                          "edit_trace_files":[str(self.edit)],"preserve_trace_files":[str(self.protect)]*69}
                    response=await session.call_tool("model_refit_gate_keys",args)
                    self.assertFalse(response.isError,response.content)
                    body=response.structuredContent or json.loads(response.content[0].text)
                    self.assertEqual(body["trace_input_count"],70);self.assertEqual(body["resource_budget"]["unique_traces"],2)
                    full=json.loads(Path(body["fit_recording_file"]).read_text());self.assertEqual(len(full["trace_inputs"]),70)
                    self.assertTrue(full["b_bitwise_unchanged"])
                    invalid=await session.call_tool("model_refit_gate_keys",{**args,"max_input_bytes":1024})
                    self.assertTrue(invalid.isError);self.assertIn("aggregate input byte",str(invalid.content))
                    with tempfile.TemporaryDirectory() as outside:
                        path=Path(outside)/"outside.jsonl";path.write_text('{}\n')
                        invalid=await session.call_tool("model_refit_gate_keys",{**args,"edit_trace_files":[str(path)]})
                        self.assertTrue(invalid.isError);self.assertIn("inside configured roots",str(invalid.content))
        asyncio.run(check())
