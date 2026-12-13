"""Public CLI contracts and, when installed, a real MCP stdio round trip."""

import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from fixture_gguf import F32_VALUES, small_fixture


PROJECT = Path(__file__).resolve().parents[1]


def process_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def scalar_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from scalar_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from scalar_values(item)
    else:
        yield value


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = small_fixture().write(Path(self.temp.name) / "test.gguf")

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "gguf_debugger", *map(str, args)],
                              cwd=PROJECT, env=process_env(), text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)

    def good_json(self, *args):
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_inspect_tensors_and_float_slice_as_json(self):
        inspection = self.good_json("inspect", self.path)
        self.assertIsInstance(inspection, dict)
        listing = self.good_json("tensors", self.path, "--pattern", "dense", "--limit", "1")
        self.assertEqual([t["name"] for t in listing["items"]], ["dense.weight"])
        sample = self.good_json("tensor", self.path, "dense.weight", "--start", "2", "--count", "2")
        self.assertEqual(sample["values"], list(F32_VALUES[2:4]))

    def test_validate_and_hash_match_original_bytes(self):
        self.assertTrue(self.good_json("validate", self.path)["ok"])
        expected = hashlib.sha256(self.path.read_bytes()).hexdigest()
        result = self.good_json("hash", self.path)
        self.assertEqual(result["sha256"], expected)

    def test_malformed_file_and_missing_tensor_are_clean_errors(self):
        broken = Path(self.temp.name) / "broken.gguf"
        broken.write_bytes(b"this is not a GGUF file")
        for args in [("inspect", broken), ("tensor", self.path, "missing.weight")]:
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
                self.assertIsInstance(json.loads(result.stderr), dict)

    def write_trace(self, tail=b""):
        events = [
            {"event": "run", "model": "synthetic fixture, not an inference"},
            {"event": "tensor", "name": "attn_norm-0", "layer": 0},
            {"event": "tensor", "name": "ffn_down-0", "layer": 0},
            {"event": "token", "position": 1, "id": 10, "piece": "test"},
            {"event": "tensor", "name": "ffn_down-1", "layer": 1},
        ]
        path = Path(self.temp.name) / "trace.jsonl"
        path.write_bytes(b"".join((json.dumps(e) + "\n").encode() for e in events) + tail)
        return path

    def test_trace_queries_ignore_unfinished_tail_and_paginate_matches(self):
        path = self.write_trace(tail=b'{"event":"tensor","name":')
        summary = self.good_json("trace-summary", path)
        self.assertEqual(summary["counts"].get("tensor"), 3)
        self.assertTrue(summary["incomplete_final_line"])
        events = self.good_json("trace-events", path, "--pattern", "ffn_down", "--offset", "1", "--limit", "1")
        self.assertEqual([e["name"] for e in events["items"]], ["ffn_down-1"])

    def test_corrupted_complete_trace_record_is_not_silently_skipped(self):
        path = self.write_trace(tail=b'{"event": broken}\n')
        result = self.run_cli("trace-summary", path)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)


class ActivationReadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.trace = Path(self.temp.name) / "captured.jsonl"
        self.sidecar = Path(str(self.trace) + ".data.bin")

    def snapshot(self, dtype="f32", values=(1.25, -2.0, 0.5), byte_order="little"):
        code = {"f32": "f", "f16": "e", "bf16": "H", "i32": "i", "i64": "q"}[dtype]
        endian = {"little": "<", "big": ">"}[byte_order]
        payload = struct.pack(endian + str(len(values)) + code, *values)
        prefix = b"previous-record!"
        # Bytes after this tensor belong to another record and must never leak.
        self.sidecar.write_bytes(prefix + payload + struct.pack("<2f", 999, 888))
        self.run = {"event": "run", "tensor_data_byte_order": byte_order}
        self.event = {
            "event": "tensor", "name": "l_out-0", "dtype": dtype,
            "data_file": self.sidecar.name, "data_offset_bytes": len(prefix),
            "captured_bytes": len(payload), "total_elements": 4096,
            "shape": [4096, 1, 1, 1], "capture_partial": True,
        }
        self.save_events()

    def save_events(self):
        self.trace.write_text(json.dumps(self.run) + "\n" + json.dumps(self.event) + "\n",
                              encoding="utf-8")

    def test_f32_reads_sidecar_offset_and_clips_to_the_captured_prefix(self):
        from gguf_debugger.traces import activation_read
        self.snapshot()
        result = activation_read(self.trace, trace_index=1, start=1, count=16)
        self.assertEqual(result["values"], [-2.0, 0.5])
        self.assertNotIn(999, result["values"])

    def test_f16_decode_respects_the_declared_byte_order(self):
        from gguf_debugger.traces import activation_read
        for byte_order in ("little", "big"):
            with self.subTest(byte_order=byte_order):
                self.snapshot(dtype="f16", values=(0.25, -8.0), byte_order=byte_order)
                self.assertEqual(activation_read(self.trace, 1, count=2)["values"], [0.25, -8.0])

    def test_uncaptured_values_are_unavailable_even_if_more_bytes_exist(self):
        from gguf_debugger.traces import activation_read
        self.snapshot()
        with self.assertRaises(ValueError):
            activation_read(self.trace, 1, start=4, count=1)
        self.assertEqual(activation_read(self.trace, 1, start=3, count=1)["values"], [])

    def test_bf16_and_signed_indices_preserve_values_in_both_byte_orders(self):
        from gguf_debugger.traces import activation_read
        cases = {
            "bf16": ((0x3F80, 0xC020, 0x7F80, 0x7FC0), [1.0, -2.5, "Infinity", "NaN"]),
            "i32": ((-2147483648, 44, 2147483647), [-2147483648, 44, 2147483647]),
            "i64": ((-(2**63), 2**53 + 1, 2**63 - 1), [-(2**63), 2**53 + 1, 2**63 - 1]),
        }
        for byte_order in ("little", "big"):
            for dtype, (encoded, expected) in cases.items():
                with self.subTest(byte_order=byte_order, dtype=dtype):
                    self.snapshot(dtype=dtype, values=encoded, byte_order=byte_order)
                    self.assertEqual(activation_read(self.trace, 1)["values"], expected)

    def test_truncated_sidecar_is_rejected(self):
        from gguf_debugger.traces import activation_read
        self.snapshot()
        size = self.event["data_offset_bytes"] + self.event["captured_bytes"] - 1
        with self.sidecar.open("r+b") as handle:
            handle.truncate(size)
        with self.assertRaises(ValueError):
            activation_read(self.trace, 1, count=3)

    def test_sidecar_reference_cannot_escape_the_trace_directory(self):
        from gguf_debugger.traces import activation_read
        self.snapshot()
        for reference in ("../outside.bin", "/tmp/outside.bin"):
            with self.subTest(reference=reference):
                self.event["data_file"] = reference
                self.save_events()
                with self.assertRaises((ValueError, OSError)):
                    activation_read(self.trace, 1, count=1)


@unittest.skipUnless(importlib.util.find_spec("mcp") is not None,
                     "Optional MCP SDK is not installed")
class MCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root = base / "allowed"
        self.root.mkdir()
        self.work = base / "work"
        self.path = small_fixture().write(self.root / "test.gguf")
        self.outside = small_fixture().write(base / "outside.gguf")

    async def with_session(self, check):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "gguf_debugger", "mcp", "--root", str(self.root), "--work", str(self.work)],
            env=process_env(),
        )
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                await check(session)

    async def test_real_client_initializes_lists_tools_and_inspects_model(self):
        async def check(session):
            result = await session.list_tools()
            names = {tool.name for tool in result.tools}
            self.assertTrue({"model_inspect", "model_tensors", "tensor_read", "trace_start"} <= names)
            result = await session.call_tool("model_inspect", {"file": self.path.name})
            self.assertFalse(result.isError)
            # Exercise actual parsing, not merely successful transport.
            sample = await session.call_tool("tensor_read", {
                "file": self.path.name, "name": "dense.weight", "start": 1, "count": 2,
            })
            self.assertFalse(sample.isError)
            data = getattr(sample, "structuredContent", None)
            if data is None:
                data = json.loads(next(item.text for item in sample.content if item.type == "text"))
            # Structured MCP result envelopes may differ between SDK versions.
            self.assertIn(-1.0, list(scalar_values(data)))
            self.assertIn(0.25, list(scalar_values(data)))
        await asyncio.wait_for(self.with_session(check), timeout=30)

    async def test_server_rejects_files_outside_the_allowed_root(self):
        async def check(session):
            for reference in [str(self.outside), "../outside.gguf"]:
                with self.subTest(reference=reference):
                    result = await session.call_tool("model_inspect", {"file": reference})
                    self.assertTrue(result.isError)
        await asyncio.wait_for(self.with_session(check), timeout=30)


if __name__ == "__main__":
    unittest.main()
