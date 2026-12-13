"""Joint references, saved replay reuse, independent export and actual MCP calls."""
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

import test_bounded_gate_cycles as fixtures
from test_gate_code_opt import set_code
from gguf_debugger.multi_gate_cycles import plan_multi_gate_cycles,ALGORITHM
from gguf_debugger.multi_gate_export import export_multi_gate_cycles
from gguf_debugger.bounded_gate_export import export_bounded_gate_cycles
from gguf_debugger.gate_cycle_export import export_gate_cycles,_code
from gguf_debugger.provenance import source_stat

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Build native helpers and set GGUF_DEBUG_NATIVE")
class MultiGateCycleTests(unittest.TestCase):
    def setUp(self):
        fixtures.BoundedGateCycleTests.setUp(self)
        self.helper=Path(NATIVE).resolve().with_name("gguf-gate-multi-cycles")
        if not self.helper.is_file():self.skipTest("Build multi-context helper")
        old=self.request
        self.request={k:v for k,v in old.items() if k not in ("initial","inputs")}
        self.request.update(algorithm=ALGORITHM,protected_inputs=old["inputs"][:2],objective_inputs=[
            {**old["inputs"][2],"backend":"cpu","reference":"target","weight":1.},
            {**old["inputs"][3],"backend":"metal","reference":"target","weight":1.}])

    def native(self,changes=None):
        return subprocess.run([str(self.helper)],input=json.dumps({**self.request,**(changes or {})}),capture_output=True,text=True,timeout=30)

    def structural(self):
        source,target,traces,prior=fixtures.BoundedGateCycleTests.structural(self)
        objectives=[{"trace_file":str(traces[2]),"backend":"cpu","reference":"target","weight":1.},
                    {"trace_file":str(traces[3]),"backend":"metal","reference":"target","weight":1.}]
        for index,backend in enumerate(("cpu","metal")):
            values=[0.]*256;values[index*2]=values[index*2+1]=1.
            trace=self.root/f"source-reference-{index}.jsonl";replay=index==0;rid="extra-"+str(index)
            raw=struct.pack("<256fi",*values,0)
            if replay:raw+=struct.pack("<256fi",*[v*.5 for v in values],0)
            Path(str(trace)+".data.bin").write_bytes(raw)
            run={"event":"run","run_id":rid,"architecture":"qwen2moe","source_files":[{"path":str(source),"stat":source_stat(source)}],
                 "adapter_files":[],"interactive":False,"tensor_data_byte_order":"little","gpu_layers_requested":0 if backend=="cpu" else 99,
                 "n_predict":0,"replay_token_ids":[7] if replay else [],"prompt_token_count":1}
            events=[run]
            for epoch in range(1,3 if replay else 2):
                common={"event":"tensor","run_id":rid,"phase":"prefill" if epoch==1 else "decode","graph_epoch":epoch,"token_position_end_exclusive":epoch,
                    "capture_partial":False,"capture_layout":"ggml_logical_axis_0_fastest","data_file":trace.name+".data.bin","buffer_backend":"CPU" if backend=="cpu" else "MTL0"}
                events.extend([{**common,"name":"ffn_norm-0","shape":[256,1,1,1],"dtype":"f32","captured_bytes":1024,"data_offset_bytes":(epoch-1)*1028},
                               {**common,"name":"ffn_moe_topk-0","shape":[1,1,1,1],"dtype":"i32","captured_bytes":4,"data_offset_bytes":(epoch-1)*1028+1024}])
            events.append({"event":"summary","status":"completed","stop_reason":"replay_complete"})
            trace.write_text("".join(json.dumps(e)+"\n" for e in events))
            objectives.append({"trace_file":str(trace),"backend":backend,"reference":"source","weight":1.})
        return source,target,traces,objectives,prior

    def plan(self):
        source,target,traces,objectives,prior=self.structural()
        report=plan_multi_gate_cycles(source,target,traces[:2],objectives,self.root/"multi",self.helper,block=0,expert_ids=[0])
        return source,target,traces,objectives,prior,report

    def test_native_reference_objectives_change_the_selected_codes(self):
        single=self.request["objective_inputs"][:1]
        before=(self.root/"source.bin").read_bytes()
        result=self.native({"objective_inputs":single,"output_prefix":str(self.root/"target-only")})
        self.assertEqual(result.returncode,0,result.stderr);target=json.loads(result.stdout)
        self.assertGreater(target["changed_codes"],0);self.assertEqual(target["objective_errors"][0]["final_reference_error_l2"],0)
        result=self.native({"objective_inputs":[*single,{**single[0],"reference":"source","weight":16.}],"output_prefix":str(self.root/"joint")})
        self.assertEqual(result.returncode,0,result.stderr);joint=json.loads(result.stdout)
        self.assertEqual(joint["changed_codes"],0);self.assertEqual(joint["accepted_cycles"],0)
        self.assertEqual(joint["objective_errors"][1]["final_reference_error_l2"],0)
        self.assertEqual((self.root/"source.bin").read_bytes(),before);self.assertFalse(joint["model_written"])

    def test_native_rejects_invalid_objective_limits_and_changed_scale_bytes(self):
        changes=[{"objective_inputs":self.request["objective_inputs"]*5},{"max_cycles_per_row":True},{"algorithm":"bounded_four_code_cycles_q3_v2"}]
        for value in ({"backend":"cuda"},{"reference":"initial"},{"weight":0.}):
            changes.append({"objective_inputs":[{**self.request["objective_inputs"][0],**value}]})
        for i,change in enumerate(changes):
            result=self.native({**change,"output_prefix":str(self.root/f"bad-{i}")})
            self.assertNotEqual(result.returncode,0);self.assertFalse((self.root/f"bad-{i}.merged.bin").exists())
        target=self.root/"target.bin";bad=bytearray(target.read_bytes());bad[108]^=1;target.write_bytes(bad)
        result=self.native();self.assertNotEqual(result.returncode,0);self.assertIn("scales",result.stderr)
        self.assertFalse((self.root/"native.merged.bin").exists())

    def test_complete_fixed_replay_is_validated_and_only_declared_prefill_is_fitted(self):
        source,target,traces,objectives,prior,report=self.plan()
        self.assertTrue(report["numeric_gates_passed"]);self.assertEqual(report["objective_count"],4)
        self.assertEqual(report["trace_inputs"][4]["states"],2);self.assertEqual(report["trace_inputs"][4]["ignored_decode_states"],1)
        self.assertEqual(report["trace_inputs"][4]["graph_epoch"],1);self.assertEqual(report["experts"][0]["products_state_count"],16)
        original=source.read_bytes();saved=export_multi_gate_cycles(report["recording_file"],self.root/"saved.gguf")
        region=saved["changed_ranges"][0];expected=bytearray(original);expected[region["offset"]:region["offset"]+region["bytes"]]=Path(region["artifact"]).read_bytes()
        self.assertEqual(Path(saved["output"]).read_bytes(),expected);self.assertEqual(source.read_bytes(),original)
        self.assertNotEqual(source.stat().st_ino,Path(saved["output"]).stat().st_ino)
        self.assertTrue(saved["protected_products_bitwise_unchanged"]);self.assertEqual(saved["objective_rows_independently_checked"],2)
        self.assertFalse(saved["adapter_required"]);self.assertTrue(saved["parameter_count_unchanged"])
        for export in (export_gate_cycles,export_bounded_gate_cycles):
            with self.assertRaises(ValueError):export(report["recording_file"],self.root/"wrong-type.gguf")
        with patch("gguf_debugger.multi_gate_export._clonefile") as clone:
            with self.assertRaises(ValueError):export_multi_gate_cycles(prior["recording_file"],self.root/"old-type.gguf")
            clone.assert_not_called()

    def test_rehashed_poisoned_codes_input_and_reference_fail_before_clone(self):
        source,target,traces,objectives,prior,report=self.plan();file=Path(report["recording_file"]);original_json=file.read_bytes()
        expert=report["experts"][0];blob=Path(expert["artifacts"]["merged"]);original_payload=blob.read_bytes();bad=bytearray(original_payload)
        old=_code(bad,0);set_code(bad,0,0,old+1 if old<3 else old-1);blob.write_bytes(bad)
        expert["artifact_fingerprints"][str(blob)]["sha256"]=hashlib.sha256(bad).hexdigest();file.write_text(json.dumps(report))
        with patch("gguf_debugger.multi_gate_export._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"integer group"):export_multi_gate_cycles(file,self.root/"bad-code.gguf")
            clone.assert_not_called()
        blob.write_bytes(original_payload);file.write_bytes(original_json);report=json.loads(file.read_text())
        input_file=file.parent/"input-2.f32";original_input=input_file.read_bytes();bad=bytearray(original_input);struct.pack_into("<f",bad,0,2.)
        input_file.write_bytes(bad);report["input_artifacts"][str(input_file)]["sha256"]=hashlib.sha256(bad).hexdigest();file.write_text(json.dumps(report))
        with patch("gguf_debugger.multi_gate_export._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"Owned input differs"):export_multi_gate_cycles(file,self.root/"bad-input.gguf")
            clone.assert_not_called()
        input_file.write_bytes(original_input);file.write_bytes(original_json);report=json.loads(file.read_text());report["trace_inputs"][4]["reference"]="target";file.write_text(json.dumps(report))
        with patch("gguf_debugger.multi_gate_export._clonefile") as clone:
            with self.assertRaisesRegex(ValueError,"reference differs"):export_multi_gate_cycles(file,self.root/"bad-reference.gguf")
            clone.assert_not_called()

    def test_real_mcp_plan_export_preview_and_root_guards(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        source,target,traces,objectives,prior=self.structural()
        async def check():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),"--work",str(self.root/"mcp"),"--native",str(Path(NATIVE).resolve())],env={"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (reader,writer):
                async with ClientSession(reader,writer) as session:
                    await session.initialize();args={"file":str(source),"target_file":str(target),"protected_trace_files":list(map(str,traces[:2])),"objective_traces":objectives,"block":0,"expert_ids":[0]}
                    result=await session.call_tool("model_plan_multi_gate_cycles",args);self.assertFalse(result.isError,result.content)
                    body=result.structuredContent or json.loads(result.content[0].text);self.assertTrue(body["numeric_gates_passed"])
                    self.assertNotIn("cpu_input_encoded_hex",body["experts"][0]);self.assertNotIn("row_objective_original",body["experts"][0]);self.assertEqual(body["helper_processes"],1)
                    result=await session.call_tool("model_export_multi_gate_cycles",{"cycle_recording":body["recording_file"]});self.assertFalse(result.isError,result.content)
                    saved=result.structuredContent or json.loads(result.content[0].text);self.assertEqual(saved["artifact_kind"],"multi_context_gate_cycles")
                    result=await session.call_tool("model_plan_multi_gate_cycles",{**args,"protected_trace_files":["/etc/passwd",str(traces[1])]});self.assertTrue(result.isError)
        asyncio.run(check())
