"""Whole-row provenance,exact protections,poisoned ownership and actual MCP calls."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_multi_gate_cycles as fixtures
from gguf_debugger.gate_row_composition import plan_gate_row_composition,export_gate_row_composition,KIND
from gguf_debugger.multi_gate_cycles import plan_multi_gate_cycles
from gguf_debugger.multi_gate_export import export_multi_gate_cycles
from gguf_debugger.reader import GGUF

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Build native helpers and set GGUF_DEBUG_NATIVE")
class GateRowCompositionTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.MultiGateCycleTests();self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.root=self.fixture.root;self.helper=self.fixture.helper

    def parents(self,swapped=False):
        source,target,traces,objectives,prior=self.fixture.structural()
        base=plan_multi_gate_cycles(source,target,traces[:2],objectives,self.root/"base",self.helper,block=0,expert_ids=[0],max_cycles_per_row=1)
        donor=plan_multi_gate_cycles(source,target,list(reversed(traces[:2])) if swapped else traces[:2],objectives,self.root/"donor",self.helper,block=0,expert_ids=[0])
        return source,base,donor

    def plan(self):
        source,base,donor=self.parents()
        mixed=plan_gate_row_composition(base["recording_file"],donor["recording_file"],{"0":[[0,1]]},self.root/"mixed")
        return source,base,donor,mixed

    def test_export_has_exact_row_provenance_and_keeps_full_original_header(self):
        source,base,donor,mixed=self.plan();original=source.read_bytes()
        left=Path(base["experts"][0]["artifacts"]["merged"]).read_bytes();right=Path(donor["experts"][0]["artifacts"]["merged"]).read_bytes()
        expected=right[:110]+left[110:]
        self.assertNotEqual(expected,left);self.assertNotEqual(expected,right)
        self.assertEqual(Path(mixed["regions"][0]["artifact"]).read_bytes(),expected)
        saved=export_gate_row_composition(mixed["recording_file"],self.root/"saved.gguf")
        with GGUF(source) as model:offset=model.tensor("blk.0.ffn_gate_exps.weight")["file_offset"]
        self.assertEqual(Path(saved["output"]).read_bytes(),original[:offset]+expected+original[offset+220:])
        self.assertEqual(source.read_bytes(),original);self.assertNotEqual(source.stat().st_ino,Path(saved["output"]).stat().st_ino)
        self.assertEqual(saved["artifact_kind"],KIND);self.assertEqual(saved["selected_donor_rows"],1)
        self.assertEqual(saved["protected_integer_dot_checks"],64);self.assertEqual(saved["original_scale_bytes_checked"],28)
        self.assertFalse(saved["adapter_required"]);self.assertTrue(saved["parameter_count_unchanged"]);self.assertTrue(saved["native_validation_pending"])
        self.assertNotIn("numeric_gates_passed",saved);self.assertNotIn("objective_count",saved)

    def test_rehashed_integer_valid_but_wrong_row_is_rejected_before_clone(self):
        source,base,donor,mixed=self.plan();file=Path(mixed["recording_file"]);region=mixed["regions"][0];blob=Path(region["artifact"])
        raw=bytearray(blob.read_bytes());right=Path(donor["experts"][0]["artifacts"]["merged"]).read_bytes();raw[110:]=right[110:]
        blob.write_bytes(raw);region["sha256"]=hashlib.sha256(raw).hexdigest();file.write_text(json.dumps(mixed))
        with patch("gguf_debugger.gate_row_composition._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"provenance"):export_gate_row_composition(file,self.root/"poisoned.gguf")
            clone.assert_not_called()
        self.assertFalse((self.root/"poisoned.gguf").exists())

    def test_explicit_ranges_and_artifact_types_cannot_bypass_validation(self):
        source,base,donor,mixed=self.plan()
        for i,rows in enumerate((None,{}, {"0":[]},{"0":[[True,1]]},{"0":[[0,3]]},{"0":[[0,1],[0,2]]},{"0":[[0,1]],"1":[]})):
            with self.assertRaises(ValueError):plan_gate_row_composition(base["recording_file"],donor["recording_file"],rows,self.root/f"bad-{i}")
        with patch("gguf_debugger.gate_row_composition._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"typed whole-row"):export_gate_row_composition(base["recording_file"],self.root/"old.gguf")
            clone.assert_not_called()
        with patch("gguf_debugger.multi_gate_export._clonefile") as clone:
            with self.assertRaises(ValueError):export_multi_gate_cycles(mixed["recording_file"],self.root/"wrong.gguf")
            clone.assert_not_called()

    def test_individually_valid_parents_with_different_protected_order_are_rejected(self):
        source,base,donor=self.parents(swapped=True)
        with self.assertRaisesRegex(ValueError,"byte-identical"):
            plan_gate_row_composition(base["recording_file"],donor["recording_file"],{"0":[[0,1]]},self.root/"mismatched")
        self.assertFalse((self.root/"mismatched").exists())

    def test_real_mcp_plan_export_and_root_guard(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        source,base,donor=self.parents()
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),"--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (reader,writer):
                async with ClientSession(reader,writer) as session:
                    await session.initialize();args={"base_cycle_recording":base["recording_file"],"donor_cycle_recording":donor["recording_file"],"donor_row_ranges":{"0":[[0,1]]}}
                    result=await session.call_tool("model_plan_gate_row_composition",args);self.assertFalse(result.isError,result.content)
                    body=result.structuredContent or json.loads(result.content[0].text)
                    self.assertEqual(body["artifact_kind"],KIND);self.assertEqual(body["model_processes"],0);self.assertLessEqual(len(body["preview_rows"]),8)
                    result=await session.call_tool("model_export_gate_row_composition",{"composition_recording":body["recording_file"]});self.assertFalse(result.isError,result.content)
                    saved=result.structuredContent or json.loads(result.content[0].text);self.assertTrue(saved["native_validation_pending"]);self.assertEqual(saved["artifact_kind"],KIND)
                    result=await session.call_tool("model_plan_gate_row_composition",{**args,"donor_cycle_recording":"/etc/passwd"});self.assertTrue(result.isError)
        asyncio.run(check())
