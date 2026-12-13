import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from gguf_debugger.animation import animation_fragment, export_animation


class AnimationTests(unittest.TestCase):
    def test_export_escapes_trace_content_and_keeps_epoch_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            events = [
                {"event": "run", "model": "model.gguf", "filters": ["ffn_"]},
                {"event": "tensor", "tensor_id": 1, "graph_epoch": 1,
                 "name": "</script><img src=x>", "shape": [2], "dtype": "f32", "op": "MUL_MAT_ID"},
                {"event": "debug_ready", "pause_kind": "node", "graph_epoch": 1, "tensor_id": 1},
                {"event": "tensor", "tensor_id": 2, "graph_epoch": 2,
                 "name": "second", "shape": [2], "dtype": "f32", "op": "MUL_MAT_ID"},
                {"event": "debug_ready", "pause_kind": "node", "graph_epoch": 2, "tensor_id": 1},
            ]
            trace.write_text("".join(json.dumps(event) + "\n" for event in events))
            fragment, count, truncated = animation_fragment(trace)
            self.assertEqual(count, 4)
            self.assertFalse(truncated)
            encoded = re.search(r'<div hidden data-role="data">(.*?)</div>', fragment, re.S)[1]
            self.assertNotIn("</script>", encoded)
            frames = json.loads(encoded)["frames"]
            self.assertEqual(frames[1]["tensor"]["name"], events[1]["name"])
            self.assertIsNone(frames[3]["tensor"])
            self.assertEqual([frame["graph_epoch"] for frame in frames], [1, 1, 2, 2])
            output = Path(directory) / "replay.html"
            result = export_animation(trace, output, max_events=1)
            self.assertTrue(result["truncated"])
            self.assertTrue(output.read_text().startswith("<!doctype html>"))
            with self.assertRaises(FileExistsError):
                export_animation(trace, output)

    @unittest.skipUnless(shutil.which("node"), "Node is required to exercise player interactions")
    def test_recorded_paths_in_3d_and_rewinding(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            def tensor(identity, source, epoch):
                return {"event": "tensor", "tensor_id": identity, "graph_epoch": epoch,
                        "name": f"node-{identity}", "op": "ADD", "shape": [2], "dtype": "f32",
                        "sources": [{"tensor_id": source, "name": f"node-{source}", "shape": [2], "dtype": "f32"}]}
            events = [{"event": "run", "model": "model.gguf"}, tensor(1, 2, 1), tensor(3, 1, 1),
                      {"event": "debug_edit", "tensor_id": 3, "graph_epoch": 1, "factor": 0,
                       "selection":{"expert_ids":[5,21],"channel_ranges":[[0,32],[64,96]],"matched_elements":128}},
                      tensor(1, 2, 2), {"event": "summary", "status": "ok"},
                      {"event":"debug_weight_view","graph_epoch":2,"tensor_id":1,
                       "weight_view":{"status":"observed","weight_name":"fixture.weight","weight_type":"f32",
                         "weight_read_source":"canonical_gguf_for_repacked_buffer",
                         "column_start":0,"input_values":[1,2],"original_expert_id":5,"matrix_expert_id":1,
                         "cpu_reference":{"status":"computed_reference","input_type":"q8_K","max_input_quantization_abs":.01},
                         "rows":[{"output_channel":3,"weights":[-.2,.4],"observed_output":.6,"decoded_f32_dot":.6,"dot_minus_observed":0,
                                  "cpu_vec_dot":.625,"cpu_dot_minus_observed":.025}]}}]
            trace.write_text("".join(json.dumps(event) + "\n" for event in events))
            page = Path(directory) / "replay.html"
            export_animation(trace, page)
            result = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("animation_player.cjs")), str(page)],
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
