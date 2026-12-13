"""Weighted native directions,explicit initialization and typed MCP export."""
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
from gguf_debugger.bounded_gate_cycles import plan_bounded_gate_cycles
from gguf_debugger.bounded_gate_export import export_bounded_gate_cycles
from gguf_debugger.gate_cycles import plan_gate_cycles
from gguf_debugger.gate_cycle_export import export_gate_cycles,_code
from gguf_debugger.provenance import source_stat

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Build native helpers and set GGUF_DEBUG_NATIVE")
class BoundedGateCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.helper=Path(NATIVE).resolve().with_name("gguf-gate-bounded-cycles");self.old_helper=self.helper.with_name("gguf-gate-cycles")
        if not self.helper.is_file() or not self.old_helper.is_file():self.skipTest("Build both cycle helpers")
        self.before=block()*2;after=bytearray(self.before)
        for row,sign in enumerate((1,-1)):
            for col,delta in enumerate((-1,1,-2,-2)):set_code(after,row,col,sign*delta)
        self.after=bytes(after);self.norm=[]
        for index in range(4):
            values=[0.0]*256
            if index<2:values[:4]=[1,17,3,5] if index==0 else [2,-2,4,-6];values[15]=127
            else:values[0]=1 if index==2 else .5
            self.norm.append(values)
        def operand(name,data):
            file=self.root/name;file.write_bytes(data);return {"file":str(file),"offset_bytes":0,"bytes":len(data)}
        self.request={"algorithm":"bounded_four_code_cycles_q3_v2","width":256,"hidden":2,"max_cycles_per_row":256,
            "templates_per_group":256,"weight_l2_penalty":.0001,"minimum_objective_decrease":1e-16,
            "source":operand("source.bin",self.before),"initial":operand("initial.bin",self.before),"target":operand("target.bin",self.after),
            "inputs":[operand(f"norm-{i}.f32",struct.pack("<256f",*row)) for i,row in enumerate(self.norm)],"output_prefix":str(self.root/"native")}

    def native(self,change=None):
        return subprocess.run([str(self.helper)],input=json.dumps({**self.request,**(change or {})}),capture_output=True,text=True,timeout=30)

    def structural(self):
        before=block()*2;after=bytearray(before)
        for row,sign in enumerate((1,-1)):
            for col,delta in ((0,1),(3,1),(1,-1),(2,-1)):set_code(after,row,col,2*sign*delta)
        meta=[("general.architecture",STRING,"qwen2moe"),("qwen2moe.block_count",UINT32,1),("qwen2moe.expert_count",UINT32,1),
            ("qwen2moe.expert_used_count",UINT32,1),("general.alignment",UINT32,32)]
        source=make_gguf([Tensor("blk.0.ffn_gate_exps.weight",(256,2,1),11,before)],meta).write(self.root/"source.gguf")
        target=make_gguf([Tensor("blk.0.ffn_gate_exps.weight",(256,2,1),11,bytes(after))],meta).write(self.root/"target.gguf")
        traces=[]
        for index in range(4):
            values=[0.0]*256
            if index<2:values[:4]=[1+index,2+index,3+index,4+index];values[15]=127
            else:values[0]=1 if index==2 else .5
            trace=self.root/f"trace-{index}.jsonl";rid=str(index);Path(str(trace)+".data.bin").write_bytes(struct.pack("<256fi",*values,0))
            run={"event":"run","run_id":rid,"architecture":"qwen2moe","source_files":[{"path":str(source),"stat":source_stat(source)}],
                "adapter_files":[],"interactive":False,"tensor_data_byte_order":"little","gpu_layers_requested":99 if index==3 else 0,
                "n_predict":0,"replay_token_ids":[],"prompt_token_count":1}
            common={"event":"tensor","run_id":rid,"phase":"prefill","graph_epoch":1,"token_position_end_exclusive":1,
                "capture_partial":False,"capture_layout":"ggml_logical_axis_0_fastest","data_file":trace.name+".data.bin","buffer_backend":"MTL0" if index==3 else "CPU"}
            events=[run,{**common,"name":"ffn_norm-0","shape":[256,1,1,1],"dtype":"f32","captured_bytes":1024,"data_offset_bytes":0},
                {**common,"name":"ffn_moe_topk-0","shape":[1,1,1,1],"dtype":"i32","captured_bytes":4,"data_offset_bytes":1024},
                {"event":"summary","status":"completed","stop_reason":"token_limit"}]
            trace.write_text("".join(json.dumps(e)+"\n" for e in events));traces.append(trace)
        prior=plan_gate_cycles(source,target,traces[:2],traces[2:],self.root/"v1",self.old_helper,block=0,expert_ids=[0],max_cycles_per_row=1)
        self.assertTrue(prior["numeric_gates_passed"]);self.assertGreater(prior["experts"][0]["final_target_error_l2"],0)
        return source,target,traces,prior

    def test_weighted_direction_moves_when_old_balanced_family_has_no_direction(self):
        old=subprocess.run([str(self.old_helper)],input=json.dumps({**self.request,"templates_per_group":16,"output_prefix":str(self.root/"old")}),capture_output=True,text=True,timeout=30)
        self.assertEqual(old.returncode,0,old.stderr);self.assertEqual(json.loads(old.stdout)["selected_templates"],0)
        result=self.native();self.assertEqual(result.returncode,0,result.stderr);r=json.loads(result.stdout)
        self.assertTrue(r["numeric_gates_passed"]);self.assertEqual(r["selected_templates"],1);self.assertEqual(r["all_subfamily_counts"],{"balanced_unit":0,"other_unit":0,"weighted":1})
        self.assertEqual(r["accepted_cycles"],2);self.assertEqual(r["changed_codes"],8);self.assertEqual(r["final_target_error_l2"],0)
        self.assertEqual(r["initial_protected_bit_differences"],0);self.assertEqual(r["protected_bit_differences"],0);self.assertEqual(r["integer_constraint_violations"],0)
        self.assertEqual(Path(r["artifacts"]["merged"]).read_bytes(),self.after);self.assertEqual(r["sample_cycles"][0]["coefficients"],[-1,1,-2,-2])
        data=Path(r["artifacts"]["products"]).read_bytes();self.assertEqual(data[:16],data[32:48]);self.assertEqual(data[:16],data[64:80])
        self.assertTrue(all(a>b for a,b in zip(r["row_objective_initial"],r["row_objective_final"])));self.assertEqual((self.root/"initial.bin").read_bytes(),self.before)
        self.assertFalse(r["model_written"]);self.assertEqual(r["model_processes"],0)

    def test_invalid_bounds_initial_scales_and_integer_constraints_fail_before_publication(self):
        for index,change in enumerate(({"max_cycles_per_row":True},{"templates_per_group":257},{"algorithm":"balanced_four_code_cycles_q3_v1"})):
            result=self.native({**change,"output_prefix":str(self.root/f"bad-{index}")});self.assertNotEqual(result.returncode,0);self.assertFalse((self.root/f"bad-{index}.merged.bin").exists())
        bad=bytearray(self.before);set_code(bad,0,0,1);(self.root/"initial.bin").write_bytes(bad)
        result=self.native();self.assertNotEqual(result.returncode,0);self.assertIn("initial violates",result.stderr);self.assertFalse((self.root/"native.merged.bin").exists())
        bad=bytearray(self.before);bad[108]^=1;(self.root/"initial.bin").write_bytes(bad)
        result=self.native();self.assertNotEqual(result.returncode,0);self.assertIn("scales",result.stderr)
        (self.root/"initial.bin").write_bytes(self.before);self.assertEqual(self.native().returncode,0)
        before=(self.root/"native.merged.bin").read_bytes();self.assertNotEqual(self.native().returncode,0);self.assertEqual((self.root/"native.merged.bin").read_bytes(),before)

    def test_continuation_products_typed_export_and_independent_poisoned_code_guard(self):
        source,target,traces,prior=self.structural();original=source.read_bytes();initial=Path(prior["recording_file"])
        report=plan_bounded_gate_cycles(source,target,initial,traces[:2],traces[2:],self.root/"v2",self.helper,block=0,expert_ids=[0])
        self.assertTrue(report["numeric_gates_passed"]);self.assertTrue(report["no_template_truncation"]);expert=report["experts"][0]
        old_products=Path(prior["experts"][0]["artifacts"]["products"]).read_bytes();products=Path(expert["artifacts"]["products"]).read_bytes()
        self.assertEqual(old_products[32:64],products[32:64]);self.assertLess(expert["final_target_error_l2"],expert["initial_target_error_l2"])
        recording=Path(report["recording_file"]);saved=export_bounded_gate_cycles(recording,self.root/"saved.gguf");region=saved["changed_ranges"][0]
        expected=bytearray(original);expected[region["offset"]:region["offset"]+region["bytes"]]=Path(expert["artifacts"]["merged"]).read_bytes()
        self.assertEqual(Path(saved["output"]).read_bytes(),expected);self.assertEqual(source.read_bytes(),original);self.assertNotEqual(source.stat().st_ino,Path(saved["output"]).stat().st_ino)
        from experiments.row_causality_research import validate_prepared_export
        contract={"candidates":[{"name":"fixture"}],"expected_export_kind":"bounded_gate_cycles","expected_export_algorithm":"bounded_four_code_cycles_q3_v2",
            "expected_cycle_recording_sha256":saved["cycle_recording_sha256"],"expected_initial_cycle_recording_sha256":saved["initial_cycle_recording_sha256"],
            "source_sha256":saved["source_sha256"],"source_bytes":saved["bytes"]}
        validate_prepared_export(saved,contract)
        for change in ({"algorithm":"balanced_four_code_cycles_q3_v1"},{"initial_cycle_recording_sha256":"0"*64},{"no_template_truncation":False},{"adapter_required":True}):
            with self.assertRaises(ValueError):validate_prepared_export({**saved,**change},contract)
        with patch("gguf_debugger.gate_cycle_export._clonefile") as clone:
            with self.assertRaises(ValueError):export_gate_cycles(recording,self.root/"wrong-v1.gguf")
            clone.assert_not_called()
        with patch("gguf_debugger.bounded_gate_export._clonefile") as clone:
            with self.assertRaises(ValueError):export_bounded_gate_cycles(initial,self.root/"wrong-v2.gguf")
            clone.assert_not_called()
        blob=Path(expert["artifacts"]["merged"]);bad=bytearray(blob.read_bytes());old=_code(bad,0);set_code(bad,0,0,old+1 if old<3 else old-1);blob.write_bytes(bad)
        expert["artifact_fingerprints"][str(blob)]["sha256"]=hashlib.sha256(bad).hexdigest();recording.write_text(json.dumps(report))
        with patch("gguf_debugger.bounded_gate_export._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"integer group"):export_bounded_gate_cycles(recording,self.root/"poisoned.gguf")
            clone.assert_not_called()

    def test_initial_metadata_poison_and_changed_normalized_input_cannot_bypass_native_guards(self):
        source,target,traces,prior=self.structural();recording=Path(prior["recording_file"]);recorded=recording.read_bytes()
        blob=Path(prior["experts"][0]["artifacts"]["merged"]);initial=blob.read_bytes();bad=bytearray(initial);set_code(bad,0,0,2);blob.write_bytes(bad)
        prior["experts"][0]["artifact_fingerprints"][str(blob)]["sha256"]=hashlib.sha256(bad).hexdigest();recording.write_text(json.dumps(prior))
        with self.assertRaisesRegex(ValueError,"initial violates"):
            plan_bounded_gate_cycles(source,target,recording,traces[:2],traces[2:],self.root/"bad-init",self.helper,block=0,expert_ids=[0])
        self.assertEqual(json.loads((self.root/"bad-init/cycles.json").read_text())["status"],"failed")
        blob.write_bytes(initial);recording.write_bytes(recorded)
        sidecar=Path(str(traces[2])+".data.bin");raw=bytearray(sidecar.read_bytes());struct.pack_into("<f",raw,0,2.0);sidecar.write_bytes(raw)
        with patch("gguf_debugger.bounded_gate_cycles.subprocess.Popen") as native:
            with self.assertRaisesRegex(ValueError,"same four normalized"):
                plan_bounded_gate_cycles(source,target,recording,traces[:2],traces[2:],self.root/"bad-input",self.helper,block=0,expert_ids=[0])
            native.assert_not_called()

    def test_real_mcp_continuation_export_bounded_preview_and_initial_root_guards(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        source,target,traces,prior=self.structural()
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),"--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (reader,writer):
                async with ClientSession(reader,writer) as session:
                    await session.initialize();args={"file":str(source),"target_file":str(target),"initial_cycle_recording":prior["recording_file"],"block":0,"expert_ids":[0],
                        "protected_trace_files":list(map(str,traces[:2])),"edit_trace_files":list(map(str,traces[2:]))}
                    result=await session.call_tool("model_plan_bounded_gate_cycles",args);self.assertFalse(result.isError,result.content)
                    body=result.structuredContent or json.loads(result.content[0].text);self.assertTrue(body["numeric_gates_passed"])
                    self.assertNotIn("cpu_input_encoded_hex",body["experts"][0]);self.assertNotIn("row_objective_initial",body["experts"][0]);self.assertEqual(body["helper_processes"],1)
                    result=await session.call_tool("model_export_bounded_gate_cycles",{"cycle_recording":body["recording_file"]});self.assertFalse(result.isError,result.content)
                    saved=result.structuredContent or json.loads(result.content[0].text);self.assertEqual(saved["artifact_kind"],"bounded_gate_cycles");self.assertTrue(saved["initial_payloads_verified"])
                    result=await session.call_tool("model_plan_bounded_gate_cycles",{**args,"initial_cycle_recording":"/etc/passwd"});self.assertTrue(result.isError)
        asyncio.run(check())
