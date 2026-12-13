"""Linear merge preflight has immutable inputs and auditable quantized outputs."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import test_channels as fixture
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.gate_activation import export_gate_activation
from gguf_debugger.gate_merge_probe import probe_gate_merge

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for quantized merge probes")
class GateMergeProbeTests(unittest.TestCase):
    def request(self, root, kind, width, matrix):
        def operand(name, data):
            path=root/name;path.write_bytes(data)
            return {"file":str(path),"offset_bytes":0,"bytes":len(data)}
        return {"activation":"linear","weight_type":kind,"width":width,"hidden":2,"gain":1.0,
            "weight":operand("matrix.bin",matrix),
            "key":operand("key.bin",struct.pack(f"<{width}f",1,*([0]*(width-1)))),
            "delta":operand("delta.bin",struct.pack("<2f",.5,-.25)),
            "states":[{"id":"test","backend":"cpu",
                "input":operand("input.bin",struct.pack(f"<{width}f",*([1]*width))),
                "reference":operand("reference.bin",struct.pack("<2f",*([width*.25]*2)))}],
            "output_prefix":str(root/"probe")}

    def call(self, request):
        helper=Path(NATIVE).resolve().with_name("gguf-gate-merge-probe")
        return subprocess.run([str(helper)],input=json.dumps(request),text=True,capture_output=True,timeout=20)

    def test_f32_known_update_zero_gain_and_overwrite_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);matrix=struct.pack("<16f",*([.25]*16))
            request=self.request(root,"f32",8,matrix);result=self.call(request)
            self.assertEqual(result.returncode,0,result.stderr);data=json.loads(result.stdout)
            self.assertEqual(data["roundtrip_changed_bytes"],0)
            self.assertEqual(data["merged_changed_weight_values"],2)
            self.assertEqual(data["states"][0]["source_reference_max_abs"],0)
            self.assertEqual(data["states"][0]["merged_effect"]["delta_l2_error"],0)
            self.assertEqual((root/"matrix.bin").read_bytes(),matrix)
            merged=(root/"probe.merged.bin").read_bytes()
            again=self.call(request);self.assertEqual(again.returncode,1)
            self.assertIn("already exists",again.stderr);self.assertEqual((root/"probe.merged.bin").read_bytes(),merged)
            request.update(gain=0,output_prefix=str(root/"identity"))
            identity=self.call(request);self.assertEqual(identity.returncode,0,identity.stderr)
            self.assertEqual((root/"identity.merged.bin").read_bytes(),matrix)
            request.update(activation="relu",output_prefix=str(root/"invalid"))
            invalid=self.call(request);self.assertEqual(invalid.returncode,1);self.assertIn("nonlinear",invalid.stderr)
            self.assertFalse((root/"invalid.merged.bin").exists())

    def test_q3_matrix_products_match_independent_reference_helper(self):
        row=bytes([255])*32+bytes([170])*64+bytes([17])*8+bytes([170])*4+struct.pack("<e",.125)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);request=self.request(root,"q3_K",256,row*2)
            process=self.call(request);self.assertEqual(process.returncode,0,process.stderr)
            result=json.loads(process.stdout);state=result["states"][0]
            self.assertLess(state["source_reference_max_abs"],2e-5)
            helper=Path(NATIVE).resolve().with_name("gguf-weight-product")
            for mode in ("roundtrip","merged"):
                raw=(root/("probe."+mode+".bin")).read_bytes();self.assertEqual(len(raw),220)
                query={"weight_type":"q3_K","width":256,"column_start":0,"column_count":32,
                    "input":request["states"][0]["input"],
                    "weights":[{"file":result["artifacts"][mode],"offset_bytes":i*110,"bytes":110} for i in range(2)]}
                ref=subprocess.run([str(helper)],input=json.dumps(query),text=True,capture_output=True,timeout=10)
                self.assertEqual(ref.returncode,0,ref.stderr)
                with Path(result["artifacts"]["products"]).open("rb") as handle:
                    handle.seek(state["products"][mode]["offset_bytes"]);values=struct.unpack("<2f",handle.read(8))
                self.assertEqual(list(values),[r["cpu_vec_dot"] for r in json.loads(ref.stdout)["rows"]])
            self.assertEqual((root/"matrix.bin").read_bytes(),row*2)

    def test_real_mcp_probe_keeps_original_routes_and_rejects_relu(self):
        fixture.ChannelNativeTests.setUp(self)
        adapter=self.root/"linear.gguf"
        export_gate_lora(self.model,adapter,1,{2:[1]+[0]*31},{2:[.1]+[0]*31})
        traces=[]
        for gpu in (0,99):
            path=self.root/f"original-{gpu}.jsonl"
            command=[NATIVE,"--model",str(self.model),"--prompt","Hi B","--output",str(path),
                "--n-predict","0","--ctx-size","128","--gpu-layers",str(gpu),"--save-logits","--save-tensor-data",
                "--filter","ffn_norm-1","--filter","ffn_moe_gate-1","--filter","ffn_moe_topk-1"]
            process=subprocess.run(command,text=True,capture_output=True,timeout=30)
            self.assertEqual(process.returncode,0,process.stderr);traces.append(path)
        helper=Path(NATIVE).resolve().with_name("gguf-gate-merge-probe")
        result=probe_gate_merge(self.model,adapter,traces,self.root/"probe",helper)
        self.assertFalse(result["model_written"]);self.assertEqual(result["model_processes"],0)
        self.assertEqual(result["expert_ids"],[2]);self.assertEqual(len(result["experts"][0]["states"]),2)
        self.assertEqual({s["backend"] for s in result["experts"][0]["states"]},{"cpu","metal"})
        relu=self.root/"relu.gguf";export_gate_activation(self.model,adapter,relu)
        with self.assertRaisesRegex(ValueError,"nonlinear"):
            probe_gate_merge(self.model,relu,traces,self.root/"invalid",helper)
        self.assertFalse((self.root/"invalid").exists())
        try:
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:self.skipTest("Install MCP SDK to check stdio roundtrip")
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp",
                "--root",str(self.root),"--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())])
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    response=await session.call_tool("model_probe_gate_merge",{"file":str(self.model),"adapter_file":str(adapter),"trace_files":list(map(str,traces))})
                    self.assertFalse(response.isError,response.content)
                    body=response.structuredContent or json.loads(response.content[0].text)
                    self.assertFalse(body["model_written"]);self.assertEqual(body["experts"][0]["state_count"],2)
                    self.assertTrue(Path(body["recording_file"]).is_file())
                    wrong=await session.call_tool("model_probe_gate_merge",{"file":str(self.model),"adapter_file":str(adapter),
                        "trace_files":list(map(str,traces)),"encoding_mode":"q3_locked_scales"})
                    self.assertTrue(wrong.isError)
                    self.assertIn("requires canonical Q3_K",str(wrong.content))
        asyncio.run(check())
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)
