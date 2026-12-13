"""Conditional weight edits are checked against full native fixture inference."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_moe
import test_ffn_replay as fixture
from gguf_debugger.ffn_bundle import write_ffn_bundle
from gguf_debugger.ffn_weights import compare_ffn_gate_weights
from gguf_debugger.logits import _read_index, _read_row
from gguf_debugger.reader import GGUF

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE and sys.platform=="darwin","Requires native FFN and Darwin COW")
class FFNWeightTests(unittest.TestCase):
    capture_projection=fixture.ConnectedFFNTests.capture_projection

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.bundle=self.root/"block.gguf"
        trace,self.model=self.capture_projection()
        write_ffn_bundle(trace,self.model,self.bundle,1,0,[2,3,69])
        self.devices=json.loads(trace.read_text().splitlines()[0])["available_backend_devices"]
        self.candidate=self.root/"candidate.gguf";shutil.copyfile(self.model,self.candidate)
        with GGUF(self.candidate) as packed:t=packed.tensor("blk.0.ffn_gate_exps.weight")
        size=t["nbytes"]//t["dimensions"][2];self.offset=t["file_offset"]+2*size
        with self.candidate.open("r+b") as handle:
            handle.seek(self.offset);values=struct.unpack(f"<{size//4}f",handle.read(size))
            handle.seek(self.offset);handle.write(struct.pack(f"<{len(values)}f",*(v*1.5 for v in values)))
        self.helper=Path(NATIVE).with_name("gguf-ffn-replay")

    def compare(self,**kwargs):
        return compare_ffn_gate_weights(self.bundle,self.candidate,self.helper,
            expert_ids=kwargs.pop("expert_ids",[2]),margin_pairs=kwargs.pop("margin_pairs",[[2,3]]),**kwargs)

    def test_matches_full_native_logits_and_measures_a_real_weight_row_reversion(self):
        original={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.model,self.candidate,self.bundle)}
        for backend in (b for b in ("CPU","MTL0") if b in self.devices):
            with self.subTest(backend=backend):
                report=self.compare(backend=backend)
                self.assertFalse(report["persistent_weight_edit"]);self.assertFalse(report["temporary_bundle_retained"])
                self.assertEqual(report["native_processes"],3)
                self.assertGreater(report["byte_audit"]["changed_bytes_in_selected_ranges"],0)
                self.assertEqual(report["baseline"]["selected_expert_ids"],report["candidate_replay"]["selected_expert_ids"])
                self.assertEqual(report["row_probe"]["expert_id"],2)
                row=report["row_probe"]["row"];step=report["row_probe"]["row_bytes"]
                self.assertEqual(report["row_probe"]["candidate_row_offset_bytes"],self.offset+row*step)
                self.assertEqual(report["row_probe"]["byte_audit"]["protected_bytes_bitwise_identical"],self.bundle.stat().st_size-step)
                self.assertTrue(report["row_probe"]["byte_audit"]["header_and_unselected_payloads_bitwise_identical"])
                self.assertNotEqual(report["row_probe"]["measured_margin_changes"][0],0)
                self.assertEqual(report["candidate_replay"]["gate_products"]["cpu_reference"]["applicable"],backend=="CPU")
                trace=self.root/(backend+"-full.jsonl")
                completed=subprocess.run([NATIVE,"--model",str(self.candidate),"--output",str(trace),"--prompt","Hello",
                    "--gpu-layers","0" if backend=="CPU" else "99","--n-predict","0","--no-trace","--save-logits","--ctx-size","128"],
                    capture_output=True,text=True,timeout=30)
                self.assertEqual(completed.returncode,0,completed.stderr)
                index=_read_index(trace)
                with index[3].open("rb") as handle:
                    handle.seek(index[2][0]["offset_bytes"]);scores=_read_row(handle,index[1]["tokenizer"]["vocab_size"],index[1]["tensor_data_byte_order"])
                for token,value in zip([2,3,69],report["candidate_replay"]["projection"]["logits"]):
                    self.assertAlmostEqual(value,scores[token],delta=1e-5)
        for p,sha in original.items():self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),sha)
        self.assertFalse(list(self.root.glob(".ffn-gate-effect-*")))

    def test_absent_ids_and_invalid_coordinates_cannot_be_treated_as_interventions(self):
        absent=self.compare(expert_ids=[1])
        self.assertEqual(absent["unreached_expert_ids"],[1]);self.assertEqual(absent["changed_ranges"],[])
        self.assertEqual(absent["native_processes"],2);self.assertIsNone(absent["row_probe"])
        self.assertEqual(absent["margins"][0]["actual_change"],0)
        for kwargs in ({"expert_ids":[]},{"expert_ids":[True]},{"expert_ids":[2,2]},{"expert_ids":[3]},
                {"margin_pairs":[[2,4]]},{"margin_pairs":[[True,3]]},{"probe_top_row":1},
                {"row_ranges":{}},{"row_ranges":{"2":[]}},{"row_ranges":{"2":[[0,33]]}},
                {"row_ranges":{"2":[[0,3],[2,4]]}}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):self.compare(**kwargs)
        self.candidate=write_tiny_moe(self.root/"wrong-block.gguf",layers=2)
        with self.assertRaisesRegex(ValueError,"Final block"):
            self.compare()
        self.assertFalse(list(self.root.glob(".ffn-gate-effect-*")))

    def test_row_ranges_match_partial_persistent_weights_on_cpu_and_metal(self):
        original={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.model,self.candidate,self.bundle)}
        masked=self.root/"masked-full.gguf";shutil.copyfile(self.candidate,masked)
        with GGUF(self.model) as g:t=g.tensor("blk.0.ffn_gate_exps.weight")
        rb=t["nbytes"]//t["dimensions"][2]//32
        with self.model.open("rb") as source,masked.open("r+b") as changed:
            source.seek(self.offset+rb);payload=source.read(15*rb)
            changed.seek(self.offset+rb);changed.write(payload)
        ranges={"2":[[0,1],[16,32]]}
        for backend in (b for b in ("CPU","MTL0") if b in self.devices):
            with self.subTest(backend=backend):
                report=self.compare(backend=backend,row_ranges=ranges,probe_top_row=False)
                self.assertEqual(report["row_ranges"],ranges);self.assertEqual(report["native_processes"],2)
                self.assertIsNone(report["row_probe"])
                baseline=report["baseline"]["gate_products"]["experts"][0]["values"]
                actual=report["candidate_replay"]["gate_products"]["experts"][0]["values"]
                self.assertEqual(actual[1:16],baseline[1:16])
                trace=self.root/(backend+"-masked.jsonl")
                completed=subprocess.run([NATIVE,"--model",str(masked),"--output",str(trace),"--prompt","Hello",
                    "--gpu-layers","0" if backend=="CPU" else "99","--n-predict","0","--no-trace","--save-logits","--ctx-size","128"],
                    capture_output=True,text=True,timeout=30)
                self.assertEqual(completed.returncode,0,completed.stderr)
                index=_read_index(trace)
                with index[3].open("rb") as handle:scores=_read_row(handle,260,index[1]["tensor_data_byte_order"])
                for token,value in zip([2,3,69],report["candidate_replay"]["projection"]["logits"]):
                    self.assertAlmostEqual(value,scores[token],delta=1e-5)
                with masked.open("rb") as handle:
                    handle.seek(self.offset);expected=handle.read(32*rb)
                self.assertEqual(report["changed_ranges"][0]["sha256"],hashlib.sha256(expected).hexdigest())
        for file,sha in original.items():self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(),sha)

    def test_real_mcp_saves_vectors_and_returns_bounded_weight_coordinates(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    args={"bundle_file":str(self.bundle),"candidate_file":str(self.candidate),"expert_ids":[2],"margin_pairs":[[2,3]],
                        "row_ranges":{"2":[[0,1],[16,32]]}}
                    response=await session.call_tool("ffn_compare_gate_weights",args)
                    self.assertFalse(response.isError,response.content)
                    body=response.structuredContent or json.loads(response.content[0].text)
                    saved=json.loads(Path(body["recording_file"]).read_text())
                    self.assertNotIn("gate_products",body["baseline"])
                    self.assertIn("gate_products",saved["baseline"])
                    self.assertEqual(body["margins"],saved["margins"])
                    self.assertEqual(body["row_ranges"],args["row_ranges"])
                    outside=await session.call_tool("ffn_compare_gate_weights",{**args,"candidate_file":"/etc/passwd"})
                    self.assertTrue(outside.isError)
                    products=await session.call_tool("ffn_replay",{"bundle_file":str(self.bundle),"record_gate_products":True})
                    self.assertFalse(products.isError,products.content)
                    preview=products.structuredContent or json.loads(products.content[0].text)
                    self.assertEqual(preview["gate_products"]["values_in"],"recording_file")
                    self.assertEqual(preview["gate_products"]["input_components"],32)
        asyncio.run(check())
