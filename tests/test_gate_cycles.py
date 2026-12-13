"""Exact four-code fixtures,typed export and real MCP;not a trained LLM."""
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
from unittest.mock import patch

from fixture_gguf import Tensor,make_gguf,STRING,UINT32
from test_gate_code_opt import block,set_code
from gguf_debugger.gate_cycles import plan_gate_cycles
from gguf_debugger.gate_cycle_export import export_gate_cycles,_q8_k
from gguf_debugger.provenance import source_stat

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Build native helpers and set GGUF_DEBUG_NATIVE")
class GateCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.helper=Path(NATIVE).resolve().with_name("gguf-gate-cycles")
        if not self.helper.is_file():self.skipTest("Build gguf-gate-cycles")
        self.before=block()*2;self.after=bytearray(self.before)
        for row,sign in enumerate((1,-1)):
            for col,delta in [(0,1),(3,1),(1,-1),(2,-1)]:set_code(self.after,row,col,sign*delta)
        self.norm=[]
        for index in range(4):
            values=[0.0]*256
            if index<2:values[:4]=[1+index,2+index,3+index,4+index];values[15]=127
            else:values[0]=1 if index==2 else .5;values[255]=127 if index==2 else 0
            self.norm.append(values)
        def operand(name,raw):
            f=self.root/name;f.write_bytes(raw);return {"file":str(f),"offset_bytes":0,"bytes":len(raw)}
        self.request={"width":256,"hidden":2,"max_cycles_per_row":64,"templates_per_group":16,"weight_l2_penalty":.0001,
            "minimum_objective_decrease":1e-16,"source":operand("source.bin",self.before),"target":operand("target.bin",self.after),
            "inputs":[operand(f"norm{i}.f32",struct.pack("<256f",*v)) for i,v in enumerate(self.norm)],"output_prefix":str(self.root/"native")}

    def native(self,change=None):
        return subprocess.run([str(self.helper)],input=json.dumps({**self.request,**(change or {})}),capture_output=True,text=True,timeout=30)

    def structural(self):
        meta=[("general.architecture",STRING,"qwen2moe"),("qwen2moe.block_count",UINT32,1),("qwen2moe.expert_count",UINT32,1),
            ("qwen2moe.expert_used_count",UINT32,1),("general.alignment",UINT32,32)]
        source=make_gguf([Tensor("blk.0.ffn_gate_exps.weight",(256,2,1),11,self.before)],meta).write(self.root/"source.gguf")
        target=make_gguf([Tensor("blk.0.ffn_gate_exps.weight",(256,2,1),11,bytes(self.after))],meta).write(self.root/"target.gguf")
        traces=[]
        for index,values in enumerate(self.norm):
            trace=self.root/f"trace-{index}.jsonl";rid=str(index)
            Path(str(trace)+".data.bin").write_bytes(struct.pack("<256fi",*values,0))
            run={"event":"run","run_id":rid,"architecture":"qwen2moe","source_files":[{"path":str(source),"stat":source_stat(source)}],
                "adapter_files":[],"interactive":False,"tensor_data_byte_order":"little","gpu_layers_requested":99 if index==3 else 0,
                "n_predict":0,"replay_token_ids":[],"prompt_token_count":1}
            common={"event":"tensor","run_id":rid,"phase":"prefill","graph_epoch":1,"token_position_end_exclusive":1,
                "capture_partial":False,"capture_layout":"ggml_logical_axis_0_fastest","data_file":trace.name+".data.bin",
                "buffer_backend":"MTL0" if index==3 else "CPU"}
            events=[run,{**common,"name":"ffn_norm-0","shape":[256,1,1,1],"dtype":"f32","captured_bytes":1024,"data_offset_bytes":0},
                {**common,"name":"ffn_moe_topk-0","shape":[1,1,1,1],"dtype":"i32","captured_bytes":4,"data_offset_bytes":1024},
                {"event":"summary","status":"completed","stop_reason":"token_limit"}]
            trace.write_text("".join(json.dumps(e)+"\n" for e in events));traces.append(trace)
        return source,target,traces

    def test_known_cycles_reach_targets_with_bitwise_products_and_original_scales(self):
        result=self.native();self.assertEqual(result.returncode,0,result.stderr);r=json.loads(result.stdout)
        self.assertTrue(r["numeric_gates_passed"]);self.assertEqual(r["accepted_cycles"],2);self.assertEqual(r["changed_codes"],8)
        self.assertEqual(r["protected_bit_differences"],0);self.assertEqual(r["integer_constraint_violations"],0)
        self.assertEqual(r["final_target_error_l2"],0);self.assertEqual(Path(r["artifacts"]["merged"]).read_bytes(),self.after)
        self.assertEqual(r["cpu_input_encoded_hex"],[_q8_k(v)[0].hex() for v in self.norm[:3]])
        self.assertEqual((self.root/"source.bin").read_bytes(),self.before)
        self.assertEqual(r["sample_cycles"][0]["columns"],[0,3,1,2])
        data=Path(r["artifacts"]["products"]).read_bytes();self.assertEqual(data[:16],data[32:48])
        self.assertFalse(r["model_written"]);self.assertEqual(r["model_processes"],0)

    def test_bounds_zero_scales_and_overwrite_cannot_create_unverified_outputs(self):
        for index,change in enumerate([{"width":0},{"max_cycles_per_row":True},{"templates_per_group":17},{"weight_l2_penalty":float("nan")} ]):
            result=self.native({**change,"output_prefix":str(self.root/f"bad{index}")})
            self.assertNotEqual(result.returncode,0);self.assertFalse((self.root/f"bad{index}.merged.bin").exists())
        self.assertEqual(self.native().returncode,0);raw=(self.root/"native.merged.bin").read_bytes()
        self.assertNotEqual(self.native().returncode,0);self.assertEqual((self.root/"native.merged.bin").read_bytes(),raw)
        (self.root/"source.bin").write_bytes(block(0)*2);(self.root/"target.bin").write_bytes(block(0)*2)
        result=self.native({"output_prefix":str(self.root/"zero")});self.assertEqual(result.returncode,0,result.stderr)
        r=json.loads(result.stdout);self.assertEqual(r["accepted_cycles"],0);self.assertEqual(r["changed_codes"],0)
        self.assertEqual(r["protected_bit_differences"],0)

    def test_typed_plan_exports_exact_payload_and_rejects_corrupted_integer_constraints(self):
        source,target,traces=self.structural();initial=source.read_bytes()
        report=plan_gate_cycles(source,target,traces[:2],traces[2:],self.root/"plan",self.helper,block=0,expert_ids=[0])
        self.assertTrue(report["numeric_gates_passed"]);recording=Path(report["recording_file"]);before=recording.read_bytes()
        output=self.root/"saved.gguf";export=export_gate_cycles(recording,output)
        region=export["changed_ranges"][0];expected=bytearray(initial);expected[region["offset"]:region["offset"]+220]=self.after
        self.assertEqual(output.read_bytes(),expected);self.assertEqual(source.read_bytes(),initial);self.assertEqual(recording.read_bytes(),before)
        self.assertNotEqual(source.stat().st_ino,output.stat().st_ino);self.assertEqual(export["artifact_kind"],"exact_gate_cycles")
        blob=Path(report["experts"][0]["artifacts"]["merged"]);data=bytearray(blob.read_bytes());set_code(data,0,0,2);blob.write_bytes(data)
        report["experts"][0]["artifact_fingerprints"][str(blob)]["sha256"]=hashlib.sha256(data).hexdigest();recording.write_text(json.dumps(report))
        with patch("gguf_debugger.gate_cycle_export._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"integer group"):
                export_gate_cycles(recording,self.root/"corrupted.gguf")
            clone.assert_not_called()
        self.assertFalse((self.root/"corrupted.gguf").exists())

    def test_real_mcp_saves_typed_plan_and_export_without_reading_outside_roots(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        source,target,traces=self.structural()
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();args={"file":str(source),"target_file":str(target),"block":0,"expert_ids":[0],
                        "protected_trace_files":list(map(str,traces[:2])),"edit_trace_files":list(map(str,traces[2:]))}
                    result=await session.call_tool("model_plan_gate_cycles",args);self.assertFalse(result.isError,result.content)
                    body=result.structuredContent or json.loads(result.content[0].text);self.assertTrue(body["numeric_gates_passed"])
                    self.assertNotIn("cpu_input_encoded_hex",body["experts"][0]);self.assertEqual(body["helper_processes"],1)
                    result=await session.call_tool("model_export_gate_cycles",{"cycle_recording":body["recording_file"]})
                    self.assertFalse(result.isError,result.content);saved=result.structuredContent or json.loads(result.content[0].text)
                    self.assertTrue(saved["protected_products_bitwise_unchanged"]);self.assertTrue(Path(saved["output"]).is_file())
                    outside=await session.call_tool("model_plan_gate_cycles",{**args,"protected_trace_files":["/etc/passwd",str(traces[1])]})
                    self.assertTrue(outside.isError)
        asyncio.run(check())
