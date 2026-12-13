"""Known-answer discrete products and a real MCP round trip, without a trained LLM."""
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
from experiments.summarize_weight_view import decode
from gguf_debugger.expert_lora import export_gate_lora
from gguf_debugger.gate_code_opt import optimize_gate_codes
from gguf_debugger.provenance import source_stat

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


def block(scale=.125):
    return bytes([255])*32+bytes(64)+bytes([17])*8+bytes([170])*4+struct.pack("<e",scale)


def set_code(data,row,column,value):
    start=row*110;lane=column%32;half=column//128;group=column%128//32
    index=start+32+half*32+lane;shift=2*group;mask=1<<(half*4+group)
    data[index]=(data[index]&~(3<<shift))|(((value+4)&3)<<shift)
    data[start+lane]=(data[start+lane]|mask) if value>=0 else (data[start+lane]&~mask)


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE to test the bounded gate code helper")
class GateCodeOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.helper=Path(NATIVE).resolve().with_name("gguf-gate-code-opt")
        if not self.helper.exists():self.skipTest("Build gguf-gate-code-opt")
        self.source=block()*2;self.initial=bytearray(self.source)
        for row,code in enumerate((2,-2)):
            for column in (0,1):set_code(self.initial,row,column,code)
        def operand(name,data):
            path=self.root/name;path.write_bytes(data);return {"file":str(path),"offset_bytes":0,"bytes":len(data)}
        self.request={"activation":"linear","weight_type":"q3_K","width":256,"hidden":2,"gain":2,"iterations":4,
            "rho":.01,"weight_l2_penalty":.001,"gates":{"protected_max_abs":.05,"protected_l2_ratio_max":.25,"edit_relative_max":.05},
            "weight":operand("source.bin",self.source),"initial":operand("initial.bin",self.initial),
            "key":operand("a.bin",struct.pack("<256f",1,1,*([0]*254))),"delta":operand("b.bin",struct.pack("<2f",.125,-.125)),
            "states":[],"output_prefix":str(self.root/"fit")}
        for backend in ("cpu","metal"):
            for index,role in ((0,"edit_prefill"),(1,"preserve")):
                x=[0]*256;x[index]=1
                self.request["states"].append({"id":f"{backend}-{index}","backend":backend,"role":role,
                    "input":operand(f"{backend}-{index}.bin",struct.pack("<256f",*x))})

    def call(self,request=None):
        return subprocess.run([str(self.helper)],input=json.dumps(request or self.request),capture_output=True,text=True,timeout=20)

    def test_admm_retains_edit_and_repairs_protected_product_with_original_scales(self):
        p=self.call();self.assertEqual(p.returncode,0,p.stderr);r=json.loads(p.stdout)
        self.assertTrue(r["numerical_passed"]);self.assertEqual(r["selected_iteration"],1);self.assertEqual(r["executed_iterations"],1)
        # Two duplicate one-hot constraints per column. The exact continuous
        # first update rounds to +/-0.25 at column0 and0 at protected column1.
        for sign in (1,-1):
            target=sign*.25;initial=sign*.25
            edit=(2*target+.01*initial)/(2+.011);protected=(.01*initial)/(2+.011)
            self.assertEqual(round(edit/.125),sign*2);self.assertEqual(round(protected/.125),0)
        after=Path(r["artifacts"]["merged"]).read_bytes();values=decode(after,"q3_K")
        self.assertEqual(values[0],.25);self.assertEqual(values[256],-.25)
        self.assertEqual(values[1],0);self.assertEqual(values[257],0)
        for start in (0,110):self.assertEqual(after[start+96:start+110],self.source[start+96:start+110])
        self.assertEqual(r["retained_metrics"]["protected_max_abs"],0)
        self.assertLess(r["retained_metrics"]["objective"],r["initial_metrics"]["objective"])
        with Path(r["artifacts"]["products"]).open("rb") as f:
            for state in r["states"]:
                f.seek(state["products"]["optimized"]["offset_bytes"]);actual=struct.unpack("<2f",f.read(8))
                self.assertEqual(actual,(.25,-.25) if state["role"]=="edit_prefill" else (0,0))
        self.assertEqual((self.root/"source.bin").read_bytes(),self.source)
        self.assertFalse(r["model_written"]);self.assertEqual(r["model_processes"],0)

    def test_zero_scale_unreachable_target_is_retained_as_failed_numeric_evidence(self):
        (self.root/"source.bin").write_bytes(block(0)*2);(self.root/"initial.bin").write_bytes(block(0)*2)
        p=self.call();self.assertEqual(p.returncode,0,p.stderr);r=json.loads(p.stdout)
        self.assertFalse(r["numerical_passed"]);self.assertIsNone(r["selected_iteration"])
        self.assertEqual(r["executed_iterations"],4);self.assertEqual(r["changed_bytes"],0)
        self.assertEqual(Path(r["artifacts"]["merged"]).read_bytes(),block(0)*2)

    def test_invalid_initial_bounds_and_overwrite_are_rejected_without_publication(self):
        invalid=[{"iterations":True},{"rho":0},{"hidden":8192,"width":4096},{"weight_type":"f32"}]
        for i,change in enumerate(invalid):
            p=self.call({**self.request,**change,"output_prefix":str(self.root/f"bad{i}")})
            self.assertEqual(p.returncode,1);self.assertFalse((self.root/f"bad{i}.merged.bin").exists())
        altered=bytearray(self.initial);set_code(altered,0,0,1);(self.root/"initial.bin").write_bytes(altered)
        p=self.call();self.assertEqual(p.returncode,1);self.assertIn("not the frozen nearest",p.stderr)
        self.assertFalse((self.root/"fit.merged.bin").exists())
        (self.root/"initial.bin").write_bytes(self.initial);p=self.call();self.assertEqual(p.returncode,0,p.stderr)
        before=(self.root/"fit.merged.bin").read_bytes();p=self.call();self.assertEqual(p.returncode,1)
        self.assertIn("already exists",p.stderr);self.assertEqual((self.root/"fit.merged.bin").read_bytes(),before)

    def structural_inputs(self):
        # A schema/operand fixture, not a trained or runnable complete LLM.
        model=make_gguf([Tensor("blk.0.ffn_gate_exps.weight",(256,2,1),11,self.source)],
            [("general.architecture",STRING,"qwen2moe"),("qwen2moe.block_count",UINT32,1),
             ("qwen2moe.expert_count",UINT32,1),("qwen2moe.expert_used_count",UINT32,1),
             ("general.alignment",UINT32,32)]).write(self.root/"source.gguf")
        adapter=self.root/"adapter.gguf";export_gate_lora(model,adapter,0,{0:[1,1]+[0]*254},{0:[.125,-.125]})
        blob=self.root/"initial.bin"
        probe={"schema":1,"status":"completed","model_written":False,"source":str(model),
            "source_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),"adapter":str(adapter),
            "adapter_sha256":hashlib.sha256(adapter.read_bytes()).hexdigest(),"block":0,"expert_ids":[0],
            "width":256,"hidden":2,"weight_type":"q3_K","gain":2,"encoding_mode":"q3_locked_scales",
            "experts":[{"expert_id":0,"status":"probed","artifacts":{"merged":str(blob)},
                "artifact_fingerprints":{str(blob):{"bytes":220,"sha256":hashlib.sha256(blob.read_bytes()).hexdigest()}}}]}
        recording=self.root/"initial-probe.json";recording.write_text(json.dumps(probe));edits=[];protected=[]
        for backend,gpu in (("cpu",0),("metal",99)):
            for col,role in ((0,"edit_prefill"),(1,"preserve")):
                path=self.root/f"{backend}-{col}.jsonl";rid=f"{backend}{col}";x=[0]*256;x[col]=1
                data=struct.pack("<256fi",*x,0);Path(str(path)+".data.bin").write_bytes(data)
                run={"event":"run","run_id":rid,"architecture":"qwen2moe","source_files":[{"path":str(model),"stat":source_stat(model)}],
                    "adapter_files":[],"interactive":False,"tensor_data_byte_order":"little","gpu_layers_requested":gpu,
                    "n_predict":0,"replay_token_ids":[],"prompt_token_count":1}
                common={"event":"tensor","run_id":rid,"phase":"prefill","graph_epoch":1,"token_position_end_exclusive":1,
                    "capture_partial":False,"capture_layout":"ggml_logical_axis_0_fastest","data_file":path.name+".data.bin",
                    "buffer_backend":"CPU" if backend=="cpu" else "MTL0"}
                events=[run,{**common,"name":"ffn_norm-0","shape":[256,1,1,1],"dtype":"f32","captured_bytes":1024,"data_offset_bytes":0},
                    {**common,"name":"ffn_moe_topk-0","shape":[1,1,1,1],"dtype":"i32","captured_bytes":4,"data_offset_bytes":1024},
                    {"event":"summary","status":"completed","stop_reason":"token_limit"}]
                path.write_text("".join(json.dumps(e)+"\n" for e in events));(edits if role=="edit_prefill" else protected).append(path)
        return model,adapter,recording,edits,protected

    def test_conflicting_roles_changed_codes_and_partial_inputs_fail_before_helper(self):
        model,adapter,probe,edits,protected=self.structural_inputs();out=self.root/"rejected"
        with patch("gguf_debugger.gate_code_opt.subprocess.Popen") as run:
            with self.assertRaisesRegex(ValueError,"Conflicting"):
                optimize_gate_codes(model,adapter,probe,[edits[0]],[edits[0]],[],out,self.helper)
            self.assertFalse(out.exists());run.assert_not_called()
            blob=self.root/"initial.bin";blob.write_bytes(self.initial+b"x")
            with self.assertRaisesRegex(ValueError,"codes changed"):
                optimize_gate_codes(model,adapter,probe,edits,protected,[],out,self.helper)
            blob.write_bytes(self.initial)
            path=edits[0];events=[json.loads(x) for x in path.read_text().splitlines()];events[1]["capture_partial"]=True
            path.write_text("".join(json.dumps(e)+"\n" for e in events))
            with self.assertRaisesRegex(ValueError,"Complete single-row"):
                optimize_gate_codes(model,adapter,probe,edits,protected,[],out,self.helper)
            run.assert_not_called()

    def test_real_mcp_optimizes_structural_recordings_and_rejects_outside_roots(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        model,adapter,probe,edits,protected=self.structural_inputs()
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),
                "--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();args={"file":str(model),"adapter_file":str(adapter),"initial_probe_recording":str(probe),
                        "edit_trace_files":list(map(str,edits)),"preserve_trace_files":list(map(str,protected)),"iterations":4}
                    response=await session.call_tool("model_optimize_gate_codes",args);self.assertFalse(response.isError,response.content)
                    body=response.structuredContent or json.loads(response.content[0].text)
                    self.assertTrue(body["numerical_passed"]);self.assertEqual(body["helper_processes"],1);self.assertEqual(body["model_processes"],0)
                    self.assertEqual(body["trace_input_count"],4);self.assertEqual(body["experts"][0]["selected_iteration"],1)
                    full=json.loads(Path(body["recording_file"]).read_text());self.assertEqual(full["experts"][0]["state_metadata"][0]["role"],"edit_prefill")
                    with tempfile.TemporaryDirectory() as outside:
                        trace=Path(outside)/"outside.jsonl";trace.write_text('{}\n')
                        invalid=await session.call_tool("model_optimize_gate_codes",{**args,"edit_trace_files":[str(trace)]})
                        self.assertTrue(invalid.isError);self.assertIn("inside configured roots",str(invalid.content))
        asyncio.run(check())
