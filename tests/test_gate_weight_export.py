"""COW gate candidates load independently and preserve every protected byte."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_channels as fixture
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.expert_weights import _clonefile
from gguf_debugger.gate_explain import _states
from gguf_debugger.gate_merge_probe import probe_gate_merge
from gguf_debugger.gate_weight_export import export_gate_probe
from gguf_debugger.logits import _read_index

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(sys.platform=="darwin" and NATIVE,"Requires Darwin clonefile and native captures")
class GateWeightExportTests(unittest.TestCase):
    def setUp(self):
        fixture.ChannelNativeTests.setUp(self)
        self.adapter=self.root/"proposal.gguf"
        export_gate_lora(self.model,self.adapter,1,{2:[1]+[0]*31},{2:[.1]+[0]*31})
        traces=[]
        for gpu in (0,99):
            path=self.capture(self.model,f"source-{gpu}",gpu);traces.append(path)
        self.probe=probe_gate_merge(self.model,self.adapter,traces,self.root/"probe",
            Path(NATIVE).resolve().with_name("gguf-gate-merge-probe"))
        self.record=Path(self.probe["recording_file"])

    def capture(self, model, label, gpu):
        path=self.root/(label+".jsonl")
        command=[NATIVE,"--model",str(model),"--prompt","Hi B","--output",str(path),"--n-predict","0",
            "--ctx-size","128","--gpu-layers",str(gpu),"--save-logits","--save-tensor-data",
            "--filter","ffn_norm-1","--filter","ffn_moe_gate-1","--filter","ffn_moe_topk-1"]
        result=subprocess.run(command,text=True,capture_output=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr);return path

    def test_candidate_loads_with_source_proposal_and_probe_offline_on_both_backends(self):
        candidate=self.root/"candidate.gguf";report=export_gate_probe(self.record,candidate)
        self.assertTrue(report["parameter_count_unchanged"]);self.assertFalse(report["adapter_required"])
        self.assertNotEqual(self.model.stat().st_ino,candidate.stat().st_ino)
        self.assertEqual(report["bytes"],self.model.stat().st_size)
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)
        a,b=self.model.read_bytes(),candidate.read_bytes();region=report["changed_ranges"][0]
        start,stop=region["offset"],region["offset"]+region["bytes"]
        self.assertEqual(a[:start],b[:start]);self.assertEqual(a[stop:],b[stop:])
        self.assertNotEqual(a[start:stop],b[start:stop])
        expert=self.probe["experts"][0];expected={}
        with Path(expert["artifacts"]["products"]).open("rb") as handle:
            for state in expert["states"]:
                handle.seek(state["products"]["merged"]["offset_bytes"])
                expected[state["backend"]]=list(struct.unpack("<32f",handle.read(128)))
        self.model.rename(self.root/"source-offline.gguf");self.adapter.rename(self.root/"proposal-offline.gguf")
        self.record.parent.rename(self.root/"probe-offline")
        for gpu in (0,99):
            trace=self.capture(candidate,f"candidate-{gpu}",gpu);index=_read_index(trace)
            self.assertEqual(index[1]["adapter_files"],[]);self.assertFalse(index[1].get("gate_key_execution"))
            self.assertEqual(len(index[1]["source_files"]),1)
            state=next(iter(_states(index,1,32,32,2).values()));slot=state["ids"].index(2)
            actual=state["gate"][slot*32:(slot+1)*32]
            self.assertLess(max(abs(a-b) for a,b in zip(actual,expected["metal" if gpu else "cpu"])),1e-6)

    def test_artifact_tampering_clone_failure_and_outside_edit_do_not_publish(self):
        blob=Path(self.probe["experts"][0]["artifacts"]["merged"]);original=blob.read_bytes()
        blob.write_bytes(original+b"x")
        with self.assertRaisesRegex(ValueError,"artifact changed"):
            export_gate_probe(self.record,self.root/"bad-blob.gguf")
        blob.write_bytes(original)
        with patch("gguf_debugger.gate_weight_export._clonefile",side_effect=OSError("clone unavailable")):
            with self.assertRaises(OSError):export_gate_probe(self.record,self.root/"bad-clone.gguf")
        def corrupt(source,destination):
            _clonefile(source,destination)
            with Path(destination).open("r+b") as handle:handle.write(b"BAD!")
        with patch("gguf_debugger.gate_weight_export._clonefile",side_effect=corrupt):
            with self.assertRaisesRegex(ValueError,"outside selected"):
                export_gate_probe(self.record,self.root/"outside.gguf")
        self.assertFalse(list(self.root.glob(".gate-merge-*")))
        for name in ("bad-blob.gguf","bad-clone.gguf","outside.gguf"):self.assertFalse((self.root/name).exists())
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_real_mcp_export_returns_an_independent_gguf(self):
        try:
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:self.skipTest("Install MCP SDK for stdio integration")
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    response=await session.call_tool("model_export_gate_probe",{"probe_recording":str(self.record),"row_ranges":{"2":[[0,1]]}})
                    self.assertFalse(response.isError,response.content)
                    result=response.structuredContent or json.loads(response.content[0].text)
                    self.assertTrue(Path(result["output"]).is_file());self.assertFalse(result["adapter_required"])
                    self.assertTrue(result["audit"]["header_and_unselected_payloads_bitwise_identical"])
                    self.assertEqual(result["row_ranges"],{"2":[[0,1]]})
                    self.assertEqual(result["changed_ranges"][0]["bytes"],32*4)
                    self.assertTrue(Path(result["recording_file"]).is_file())
        asyncio.run(check())
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_disjoint_rows_keep_exact_codes_and_other_rows_remain_original(self):
        adapter=self.root/"multirow.gguf"
        export_gate_lora(self.model,adapter,1,{2:[1]+[0]*31},{2:[.1,-.2]+[0]*29+[.3]})
        probe=probe_gate_merge(self.model,adapter,[self.root/"source-0.jsonl",self.root/"source-99.jsonl"],
            self.root/"multirow-probe",Path(NATIVE).resolve().with_name("gguf-gate-merge-probe"))
        ranges={"2":[[0,1],[31,32]]};candidate=self.root/"rows.gguf"
        result=export_gate_probe(probe["recording_file"],candidate,row_ranges=ranges)
        self.assertEqual(result["row_ranges"],ranges);self.assertEqual(len(result["changed_ranges"]),2)
        source=self.model.read_bytes();changed=candidate.read_bytes();merged=Path(probe["experts"][0]["artifacts"]["merged"]).read_bytes()
        offset=result["changed_ranges"][0]["offset"];expected=bytearray(source)
        for start,stop in ranges["2"]:expected[offset+start*128:offset+stop*128]=merged[start*128:stop*128]
        self.assertEqual(changed,expected);self.assertEqual(changed[offset+128:offset+256],source[offset+128:offset+256])
        self.assertNotEqual(merged[128:256],source[offset+128:offset+256])
        self.model.rename(self.root/"source-offline.gguf");adapter.rename(self.root/"adapter-offline.gguf")
        Path(probe["recording_file"]).parent.rename(self.root/"probe-rows-offline")
        for gpu in (0,99):
            index=_read_index(self.capture(candidate,f"rows-{gpu}",gpu))
            self.assertEqual(index[1]["adapter_files"],[])

    def test_invalid_or_empty_row_selections_fail_before_clone(self):
        from gguf_debugger.gate_weight_export import _row_selection
        bounded={"2":[[i*2,i*2+1] for i in range(160)]}
        self.assertEqual(_row_selection(bounded,[2],512),bounded)
        with self.assertRaisesRegex(ValueError,"at most160"):
            _row_selection({"2":[[i*2,i*2+1] for i in range(161)]},[2],512)
        invalid=({}, {"02":[[0,1]]}, {"2":[]}, {"2":[[True,2]]}, {"2":[[0,33]]},
            {"2":[[1,1]]}, {"2":[[2,3],[1,2]]}, {"2":[[0,2],[1,3]]}, {"2":[[0,1]]*33})
        with patch("gguf_debugger.gate_weight_export._clonefile") as clone:
            for i,ranges in enumerate(invalid):
                with self.assertRaises(ValueError):export_gate_probe(self.record,self.root/f"invalid-{i}.gguf",row_ranges=ranges)
            clone.assert_not_called()
        self.assertFalse(list(self.root.glob("invalid-*.gguf")))
