"""Live decoded weights, file identity and changed outputs without a model reload."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import unittest

import test_channels as fixture
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import iter_events
from gguf_debugger.weight_view import WeightDirectory
from gguf_debugger.path_model import export_path_model

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for live weight inspection")
class WeightViewTests(unittest.TestCase):
    setUp=fixture.ChannelNativeTests.setUp
    pause=fixture.ChannelNativeTests.pause
    start=fixture.ChannelNativeTests.start
    finish=fixture.ChannelNativeTests.finish

    def test_live_f32_rows_match_source_and_show_output_edits_and_cached_history(self):
        for gpu in (0,99):
            job,node=self.start(gpu=gpu,prompt="Hi B")
            options={"expert_id":2,"row_start":2,"row_count":3,"column_start":0,"column_count":32}
            result=self.jobs.weight_view(job,expected_pause=node["pause_id"],**options);view=result["weight_view"]
            self.assertEqual(view["status"],"observed");self.assertEqual(view["original_expert_id"],2)
            self.assertTrue(view["weight_buffer_backend"].startswith("MTL0" if gpu else "CPU"))
            self.assertEqual(view["output_buffer_backend"],"MTL0" if gpu else "CPU")
            self.assertLessEqual(view["backend_bytes_read"],65536);self.assertGreaterEqual(view["native_read_ms"],0)
            self.assertTrue(view["operands_recorded"])
            self.assertEqual(view["cpu_reference"]["status"],"not_applicable_backend" if gpu else "computed_reference")
            if not gpu:
                self.assertEqual(view["cpu_reference"]["input_type"],"f32")
                self.assertEqual(view["derived_operand_bytes"],0)
                self.assertFalse(view["cpu_reference"]["is_captured_kernel_workspace"])
            sidecar=Path(str(self.jobs.trace_path(job))+".data.bin")
            with sidecar.open("rb") as handle:
                handle.seek(view["input_storage"]["offset_bytes"])
                self.assertEqual(list(struct.unpack("<32f",handle.read(view["input_storage"]["bytes"]))),view["input_values"])
            directory=WeightDirectory()
            with GGUF(self.model) as model:directory.remember(self.model,model);tensor=model.tensor(view["weight_name"])
            run=next(iter_events(self.jobs.trace_path(job)));mapped=directory.locate(run,view,lambda p:Path(p).resolve())
            self.assertEqual(mapped["status"],"mapped");self.assertEqual(mapped["payload_bytes_read"],0)
            with self.model.open("rb") as handle:
                for row,offset in zip(view["rows"],mapped["rows"]):
                    expected=tensor["file_offset"]+(2*32+row["output_channel"])*32*4
                    self.assertEqual(offset["row_file_offset"],expected)
                    handle.seek(expected);self.assertEqual(list(struct.unpack("<32f",handle.read(128))),row["weights"])
                    with sidecar.open("rb") as saved:
                        saved.seek(row["weight_storage"]["offset_bytes"])
                        self.assertEqual(list(struct.unpack("<32f",saved.read(row["weight_storage"]["bytes"]))),row["weights"])
                    self.assertAlmostEqual(row["decoded_f32_dot"],sum(a*b for a,b in zip(row["weights"],view["input_values"])),places=10)
                    self.assertLess(abs(row["dot_minus_observed"]),1e-6)
            cached=self.jobs.weight_view(job,expected_pause=node["pause_id"],**options)
            self.assertTrue(cached["cache_hit"]);self.assertTrue(cached["snapshot_is_current"])
            self.assertEqual(cached["weight_view"],view)
            self.jobs.node_command(job,result["pause_id"],factor=0,expert_ids=[2],channel_ranges=[[2,5]])
            edited=self.pause(job,result["pause_id"])
            changed=self.jobs.weight_view(job,expected_pause=edited["pause_id"],**options)
            self.assertEqual(changed["weight_view"]["activation_revision"],1)
            if not gpu:
                self.assertTrue(changed["weight_view"]["cpu_reference"]["comparison_includes_activation_edit"])
            for before,after in zip(view["rows"],changed["weight_view"]["rows"]):
                self.assertEqual(after["observed_output"],0)
                self.assertEqual(before["weights"],after["weights"])
                self.assertEqual(before["decoded_f32_dot"],after["decoded_f32_dot"])
                if not gpu:self.assertEqual(before["cpu_vec_dot"],after["cpu_vec_dot"])
            self.assertFalse(self.jobs.weight_view(job,expected_pause=node["pause_id"],**options)["snapshot_is_current"])
            _,events=self.finish(job,{"pause_id":changed["pause_id"]})
            self.assertEqual(sum(e["event"]=="debug_weight_view" for e in events),2)
            self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_q4_decode_and_quant_block_mapping_use_original_expert_coordinates(self):
        name=b"blk.0.ffn_up_exps.weight"
        with GGUF(self.model) as model:
            tensor=model.tensor(name.decode());directory=model.tensors(limit=1000)["items"]
            data_offset=model.data_offset;alignment=model.alignment
        original=self.model.read_bytes();header=bytearray(original[:data_offset])
        quants=bytes((i%16)|((15-i%16)<<4) for i in range(16))
        row=struct.pack("<e",.125)+quants
        payload=row*(32*3);body=bytearray();offsets={}
        for item in directory:
            while len(body)%alignment:body.append(0)
            label=item["name"].encode();entry=header.index(struct.pack("<Q",len(label))+label)
            type_offset=entry+8+len(label)+4+8*item["n_dimensions"]
            struct.pack_into("<Q",header,type_offset+4,len(body));offsets[item["name"]]=data_offset+len(body)
            if label==name:
                struct.pack_into("<I",header,type_offset,2);body.extend(payload)
            else:body.extend(original[item["file_offset"]:item["file_offset"]+item["nbytes"]])
        self.model.write_bytes(header+body);tensor["file_offset"]=offsets[name.decode()]
        expected=[(i-8)*.125 for i in range(16)]+[(15-i-8)*.125 for i in range(16)]
        for gpu in (0,99):
            job,node=self.start(gpu=gpu,prompt="Hi B")
            result=self.jobs.weight_view(job,expert_id=2,row_start=7,column_count=32);view=result["weight_view"]
            self.assertEqual(view["weight_type"],"q4_0");self.assertEqual(view["rows"][0]["weights"],expected)
            self.assertEqual(view["quantization_block_elements"],32);self.assertEqual(view["quantization_block_bytes"],18)
            if not gpu:
                self.assertEqual(view["cpu_reference"]["input_type"],"q8_0")
                self.assertEqual(view["derived_operand_bytes"],34)
                self.assertEqual(view["budget_bytes_used"],view["backend_bytes_read"]+view["canonical_payload_bytes_read"]+34)
                self.assertLess(abs(view["rows"][0]["cpu_dot_minus_observed"]),1e-5)
                stored=view["cpu_reference"]["encoded_input_storage"]
                with Path(str(self.jobs.trace_path(job))+".data.bin").open("rb") as saved:
                    saved.seek(stored["offset_bytes"]);encoded=saved.read(stored["bytes"])
                self.assertEqual(len(encoded),34)
                scale=struct.unpack_from("<e",encoded)[0]
                effective=[scale*q for q in struct.unpack_from("<32b",encoded,2)]
                self.assertEqual(view["cpu_reference"]["effective_input_values"],effective)
            if view["weight_buffer_backend"]=="CPU_REPACK":
                self.assertEqual(view["weight_read_source"],"canonical_gguf_for_repacked_buffer")
                self.assertEqual(view["canonical_payload_bytes_read"],18)
                self.assertGreater(view["canonical_header_bytes_read"],0)
            directory=WeightDirectory();run=next(iter_events(self.jobs.trace_path(job)))
            mapping=directory.locate(run,view,lambda p:Path(p).resolve())
            self.assertEqual(mapping["row_bytes"],18)
            self.assertEqual(mapping["rows"][0]["row_file_offset"],tensor["file_offset"]+(2*32+7)*18)
            self.finish(job,{"pause_id":result["pause_id"]})

    def test_compact_weight_offsets_use_local_matrix_ids_with_original_expert_labels(self):
        routes=self.root/"routes.jsonl"
        result=subprocess.run([NATIVE,"--model",str(self.model),"--prompt","Hi B","--output",str(routes),
            "--n-predict","0","--ctx-size","128","--filter","ffn_moe_topk","--save-tensor-data"],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        compact=self.root/"compact.gguf";export_path_model([routes],self.model,compact)
        for gpu in (0,99):
            job,node=self.start(compact,gpu,True,prompt="Hi B")
            result=self.jobs.weight_view(job,expert_id=2,row_start=3,column_count=32);view=result["weight_view"]
            self.assertEqual(view["original_expert_id"],2);self.assertEqual(view["matrix_expert_id"],1)
            self.assertEqual(view["routing_matrix_id_space"],"compact_local")
            mapping=WeightDirectory().locate(next(iter_events(self.jobs.trace_path(job))),view,lambda p:Path(p).resolve())
            with GGUF(compact) as model:row=model.tensor(view["weight_name"])
            offset=row["file_offset"]+(1*32+3)*32*4
            self.assertEqual(mapping["rows"][0]["row_file_offset"],offset)
            with compact.open("rb") as handle:handle.seek(offset);self.assertEqual(view["rows"][0]["weights"],list(struct.unpack("<32f",handle.read(128))))
            self.finish(job,{"pause_id":result["pause_id"]})

    def test_absent_experts_invalid_views_and_exhausted_budget_are_explicit(self):
        job,node=self.start(prompt="Hi B")
        for options in ({"row_count":0},{"column_count":129},{"row_start":True},{"column_start":-1}):
            with self.assertRaises(ValueError):self.jobs.weight_view(job,**options)
        result=self.jobs.weight_view(job,expert_id=1)
        self.assertEqual(result["weight_view"]["status"],"not_routed")
        self.assertNotIn("rows",result["weight_view"])
        mapping=WeightDirectory().locate({},result["weight_view"],lambda p:Path(p))
        self.assertEqual(mapping["status"],"not_executed")
        ready=self.jobs.status(job)["debug"]
        packet={"expected_pause":ready["pause_id"],"expected_epoch":ready["graph_epoch"]+1,"expected_tensor_id":ready["tensor_id"],
                "row_start":0,"row_count":1,"column_start":0,"column_count":8}
        process=self.jobs.jobs[job]["process"];process.stdin.write(("inspect_weights "+json.dumps(packet)+"\n").encode());process.stdin.flush()
        ready=self.pause(job,ready["pause_id"]);self.assertIn("stale",ready["weight_view_error"])
        with self.assertRaises(ValueError):self.jobs.weight_view(job,row_start=32)
        ready=self.jobs.status(job)["debug"];self.assertIn("matrix",ready["weight_view_error"])
        self.finish(job,ready)
        state=self.jobs.start(self.model,"Hi B",interactive=True,breakpoints=["ffn_moe_up-0"],n_predict=0,ctx_size=128,
                              filters=["ffn_moe_up-0"],save_tensor_data=True,max_total_bytes=256,max_tensor_bytes=256)
        job=state["job_id"];node=self.pause(job);before=node["captured_bytes"]
        with self.assertRaisesRegex(ValueError,"budget"):self.jobs.weight_view(job)
        ready=self.jobs.status(job)["debug"];self.assertEqual(ready["captured_bytes"],before)
        _,events=self.finish(job,ready);self.assertFalse(any(e["event"]=="debug_weight_view" for e in events))

    def test_file_mapping_rejects_source_mutation_after_loading(self):
        job,node=self.start(prompt="Hi B");result=self.jobs.weight_view(job)
        run=next(iter_events(self.jobs.trace_path(job)))
        with self.model.open("ab") as handle:handle.write(b"changed")
        with self.assertRaisesRegex(ValueError,"source changed"):
            WeightDirectory().locate(run,result["weight_view"],lambda p:Path(p).resolve())
        self.jobs.cancel(job)
