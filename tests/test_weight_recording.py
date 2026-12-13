import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_moe
from gguf_debugger.provenance import source_stat
from gguf_debugger.reader import GGUF
from gguf_debugger.weight_recording import compare_recording, decode, _tensor_directory


class WeightRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = write_tiny_moe(self.root/"source.gguf")
        self.reference = self.root/"reference.gguf"
        self.reference.write_bytes(self.source.read_bytes())
        with GGUF(self.source) as model:
            self.tensor = model.tensor("blk.0.ffn_gate_exps.weight")
        self.offset = self.tensor["file_offset"]+(2*32+2)*128
        with self.reference.open("r+b") as file:
            file.seek(self.offset)
            file.write(struct.pack("<32f", *([.25]*32)))
        self.sidecar = self.root/"trace.jsonl.data.bin"
        self.sidecar.write_bytes(struct.pack("<32f", *([1]*32))+bytes(256))
        def storage(offset, size):
            return {"data_file": self.sidecar.name, "offset_bytes": offset, "bytes": size}
        self.packet = {"snapshot_is_current": True,
            "file_mapping": {"status": "mapped", "source": str(self.source), "source_stat": source_stat(self.source),
                "tensor": self.tensor["name"], "row_bytes": 128,
                "rows": [{"output_channel": c, "row_file_offset": self.offset+(c-2)*128} for c in (2,3)]},
            "weight_view": {"status": "observed", "operands_recorded": True, "data_byte_order": "little",
                "activation_revision": 0, "weight_type": "f32", "weight_shape": [32,32,3,1],
                "column_start": 0, "column_count": 32, "row_start": 2, "matrix_expert_id": 2,
                "original_expert_id": 2, "routing_matrix_id_space": "original", "graph_epoch": 1,
                "weight_name": self.tensor["name"], "input_storage": storage(0,128), "input_values": [1]*32,
                "rows": [{"output_channel": c, "weights": [0]*32, "weight_storage": storage(128+(c-2)*128,128),
                          "decoded_f32_dot": 0.0, "observed_output": .75} for c in (2,3)]}}
        self.recording = self.root/"snapshot.json"
        self.save()

    def save(self):
        self.recording.write_text(json.dumps(self.packet))

    def allowed(self, file):
        path = Path(file).resolve(strict=True)
        if not path.is_relative_to(self.root): raise ValueError("Outside configured roots")
        return path

    def compare(self, reference=None):
        return compare_recording(str(self.recording), str(reference or self.reference), self.allowed)

    def test_delta_dot_offsets_sentinel_and_historical_state(self):
        result = self.compare()
        row, sentinel = result["rows"]
        self.assertEqual(row["delta_dot_recorded_minus_reference"], -8.0)
        self.assertEqual(row["estimated_reference_decoded_f32_dot"], 8.0)
        self.assertEqual(row["actual_recorded_output"], .75)
        self.assertEqual(row["changed_decoded_coefficients"], 32)
        self.assertEqual(row["reference_row_file_offset"], self.offset)
        self.assertEqual(sentinel["changed_encoded_bytes"], 0)
        self.assertFalse(result["snapshot_is_current"])
        self.assertIsNone(result["pause_id"])
        self.assertEqual(result["payload_bytes_read"], 896)
        self.assertEqual(result["model_processes"], 0)

    def test_identical_reference_has_zero_delta(self):
        result = self.compare(self.source)
        self.assertTrue(all(r["changed_encoded_bytes"] == r["delta_dot_recorded_minus_reference"] == 0 for r in result["rows"]))

    def test_directory_cache_reuses_metadata_and_refreshes_changed_reference(self):
        _tensor_directory.cache_clear()
        self.compare()
        self.compare()
        self.assertEqual(_tensor_directory.cache_info().misses, 2)
        self.assertEqual(_tensor_directory.cache_info().hits, 2)
        with self.reference.open("r+b") as file:
            file.seek(self.offset)
            file.write(struct.pack("<32f", *([.5]*32)))
        result = self.compare()
        self.assertEqual(result["rows"][0]["delta_dot_recorded_minus_reference"], -16)
        self.assertEqual(_tensor_directory.cache_info().misses, 3)

    def test_altered_preview_offsets_and_versions_rejected(self):
        original = json.dumps(self.packet)
        for field,value in (("activation_revision",1),("column_count",129),("matrix_expert_id",3),
                            ("routing_matrix_id_space","compact_local"),("input_values",[2]*32)):
            self.packet=json.loads(original);self.packet["weight_view"][field]=value;self.save()
            with self.subTest(field=field), self.assertRaises(ValueError):self.compare()
        self.packet=json.loads(original);self.packet["file_mapping"]["rows"][0]["row_file_offset"]+=128;self.save()
        with self.assertRaises(ValueError):self.compare()

    def test_truncated_and_external_sidecars_rejected(self):
        self.sidecar.write_bytes(self.sidecar.read_bytes()[:-1])
        with self.assertRaises(ValueError):self.compare()
        self.packet["weight_view"]["input_storage"]["data_file"]="../trace.jsonl.data.bin";self.save()
        with self.assertRaises(ValueError):self.compare()

    def test_source_mutation_and_nonfinite_input_rejected(self):
        self.sidecar.write_bytes(struct.pack("<f",float("nan"))+self.sidecar.read_bytes()[4:])
        with self.assertRaises(ValueError):self.compare()
        with self.source.open("r+b") as file:file.seek(self.offset);file.write(b"x")
        with self.assertRaisesRegex(ValueError,"identity"):self.compare()

    def test_q3_known_constant_and_nonfinite_scale(self):
        row=bytes([255])*32+bytes([170])*64+bytes([17])*8+bytes([170])*4+struct.pack("<e",.125)
        self.assertEqual(decode(row,"q3_k",256),[.25]*256)
        with self.assertRaises(ValueError):decode(row[:-1],"q3_k",256)
        with self.assertRaises(ValueError):decode(row[:-2]+struct.pack("<e",float("nan")),"q3_k",256)

    def test_payload_budget_is_checked_before_any_operand_read(self):
        view=self.packet["weight_view"]
        view.update(weight_shape=[8192,32,3,1],weight_type="f32")
        self.save()
        self.sidecar.unlink()
        with self.assertRaisesRegex(ValueError,"64KiB"):
            self.compare()

    def test_actual_mcp_exposes_read_only_comparison(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=["-m","gguf_debugger","mcp","--root",str(self.root),"--work",str(self.root)],env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    tool=next(t for t in (await session.list_tools()).tools if t.name=="weight_recording_compare")
                    self.assertTrue(tool.annotations.readOnlyHint)
                    result=await session.call_tool(tool.name,{"recording_file":str(self.recording),"reference_file":str(self.reference)})
                    self.assertFalse(result.isError,result.content)
                    self.assertEqual(result.structuredContent["rows"][0]["delta_dot_recorded_minus_reference"],-8)
        asyncio.run(run())
