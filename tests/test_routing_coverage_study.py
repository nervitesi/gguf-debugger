import json
from pathlib import Path
import struct
import tempfile
import unittest

from experiments.routing_coverage_study import compare_generated


class GeneratedControlTests(unittest.TestCase):
    def test_full_frames_and_token_histories_are_required(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root)/name for name in ("observed.jsonl", "control.jsonl")]
            def write():
                for index, path in enumerate(paths):
                    events = [{"event": "run", "tracing_enabled": index == 0, "prompt_token_ids": [7, 8],
                               "tokenizer": {"vocab_size": 3}, "n_predict": 2},
                              {"event": "logits", "phase": "prefill", "input_position": 1,
                               "input_token_id": 8, "offset_bytes": 0, "vocab_size": 3},
                              {"event": "token", "token_id": 2, "is_eog": False},
                              {"event": "logits", "phase": "decode", "input_position": 2,
                               "input_token_id": 2, "offset_bytes": 12, "vocab_size": 3},
                              {"event": "token", "token_id": 1, "is_eog": False}]
                    path.write_text("".join(json.dumps(e)+"\n" for e in events))
                    Path(str(path)+".logits.bin").write_bytes(struct.pack("<6f", 0, 1, 2, 0, 2, 1))
            write()
            result = compare_generated(*paths)
            self.assertTrue(result["byte_identical"])
            self.assertEqual(len(result["rows"]), 2)
            for change in ("input", "tokens", "truncated", "nonfinite", "runtime"):
                write()
                events = [json.loads(line) for line in paths[1].read_text().splitlines()]
                if change == "input": events[3]["input_token_id"] = 0
                if change == "tokens": events[2]["token_id"] = 0
                if change == "runtime": events[0]["threads"] = 8
                paths[1].write_text("".join(json.dumps(e)+"\n" for e in events))
                payload = Path(str(paths[1])+".logits.bin")
                if change == "truncated": payload.write_bytes(payload.read_bytes()[:-1])
                if change == "nonfinite": payload.write_bytes(struct.pack("<f", float("nan"))+payload.read_bytes()[4:])
                with self.subTest(change=change), self.assertRaises(ValueError):
                    compare_generated(*paths)
