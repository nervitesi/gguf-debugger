"""Opt-in integration: a real MCP client drives the actual native collector.

Run with GGUF_DEBUG_NATIVE=/absolute/path/to/gguf-trace. The model is a
synthetic, untrained Llama fixture: this checks execution and persistence,
not language quality, causal attribution, or GPU compatibility.
"""

import asyncio
from contextlib import asynccontextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.request import urlopen
from urllib.error import HTTPError

from fixture_gguf import write_tiny_llama, write_tiny_moe, write_tiny_qwen2, write_tiny_split_llama
from gguf_debugger.expert_bundle import write_expert_step
from gguf_debugger.logits import compare_runs
from gguf_debugger.provenance import run_provenance
from gguf_debugger.reader import GGUF
from gguf_debugger.routing import moe_routing
from gguf_debugger.rewrite import drop_blocks


PROJECT = Path(__file__).resolve().parents[1]
NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE to enable actual native inference")
class NativeLogitComparisonTests(unittest.TestCase):
    def test_compares_final_prefill_logits_without_generating_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            model = write_tiny_llama(Path(folder) / "synthetic-untrained.gguf")
            result = subprocess.run(
                [NATIVE, "--model", str(model), "--prompt", "Hello", "--output", "-",
                 "--gpu-layers", "0", "--n-predict", "0", "--compare-prefill-logits"],
                text=True, capture_output=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertGreater(events[-1]["tensor_events"], 0)
        self.assertEqual(events[-1]["generated_tokens"], 0)
        comparison, = (event for event in events if event["event"] == "prefill_logits_comparison")
        self.assertEqual(comparison["input_position"], events[0]["prompt_token_count"] - 1)
        self.assertGreater(comparison["vocab_size"], 0)
        self.assertEqual(comparison["finite_pairs"], comparison["vocab_size"])
        self.assertEqual(comparison["nonfinite_mismatches"], 0)
        self.assertEqual(comparison["max_absolute_difference"], 0)
        self.assertEqual(comparison["mean_absolute_difference"], 0)
        self.assertEqual(comparison["rmse"], 0)

    def test_replays_each_token_including_one_after_eos(self):
        with tempfile.TemporaryDirectory() as folder:
            model = write_tiny_llama(Path(folder) / "synthetic-untrained.gguf")
            result = subprocess.run(
                [NATIVE, "--model", str(model), "--prompt", "Hello", "--output", "-",
                 "--gpu-layers", "0", "--replay-token", "3", "--replay-token", "2",
                 "--replay-token", "76"],
                text=True, capture_output=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        prompt_length = events[0]["prompt_token_count"]
        replay_ids = [3, 2, 76]
        self.assertEqual(events[0]["replay_token_ids"], replay_ids)
        comparisons = [event for event in events if event["event"] == "decode_logits_comparison"]
        self.assertEqual([row["decode_step"] for row in comparisons], [0, 1, 2])
        self.assertEqual([row["input_token_id"] for row in comparisons], replay_ids)
        self.assertEqual([row["input_position"] for row in comparisons], list(range(prompt_length, prompt_length + 3)))
        self.assertEqual([row["max_absolute_difference"] for row in comparisons], [0, 0, 0])
        self.assertEqual([row["nonfinite_mismatches"] for row in comparisons], [0, 0, 0])
        self.assertEqual(sum(event["event"] == "prefill_logits_comparison" for event in events), 1)
        self.assertTrue(any(event["event"] == "tensor" and event["phase"] == "decode" for event in events))
        self.assertEqual(events[-1]["generated_tokens"], 0)
        self.assertEqual(events[-1]["replayed_tokens"], 3)
        self.assertEqual(events[-1]["stop_reason"], "replay_complete")

    def test_rejects_token_outside_vocabulary_before_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            model = write_tiny_llama(Path(folder) / "synthetic-untrained.gguf")
            output = Path(folder) / "invalid.jsonl"
            result = subprocess.run(
                [NATIVE, "--model", str(model), "--output", str(output), "--replay-token", "260"],
                text=True, capture_output=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("replay token is outside the model vocabulary: 260", result.stderr)
            self.assertFalse(output.exists())


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE to enable actual native inference")
class NativeMoERoutingTests(unittest.TestCase):
    def test_decode_step_exports_and_replays_routed_experts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = write_tiny_moe(root / "model.gguf")
            trace = root / "trace.jsonl"
            command = [NATIVE, "--model", str(model), "--output", str(trace), "--gpu-layers", "0",
                       "--replay-token", "3", "--filter", "ffn_", "--save-tensor-data"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            bundle = root / "step.gguf"
            report = write_expert_step(trace, model, bundle, 2)
            self.assertEqual(len(report["operations"]), 3)
            with GGUF(bundle) as reader:
                self.assertTrue(reader.validate()["complete"])
                self.assertEqual(reader.tensor_count, 12)
            replay = Path(NATIVE).with_name("gguf-expert-replay")
            if replay.is_file():
                for operation in report["operations"]:
                    result = subprocess.run([str(replay), str(bundle), "CPU", str(operation["trace_index"])],
                                            capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(result.stdout)["max_abs"], 0)

    def test_real_routing_ids_map_to_the_third_expert_matrix(self):
        with tempfile.TemporaryDirectory() as folder:
            model = write_tiny_moe(Path(folder) / "synthetic-untrained-moe.gguf")
            trace = Path(folder) / "moe.jsonl"
            command = [NATIVE, "--model", str(model), "--output", str(trace),
                       "--gpu-layers", "0", "--replay-token", "3", "--save-tensor-data"]
            result = subprocess.run(command, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            mapped = moe_routing(trace, model)
            rows = mapped["items"]
            self.assertEqual(len(rows), 6)
            self.assertEqual({row["graph_epoch"] for row in rows}, {1, 2})
            self.assertEqual({row["weight_tensor"] for row in rows}, {
                "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
            })
            with GGUF(model) as gguf:
                for row in rows:
                    entry = gguf.tensor(row["weight_tensor"])
                    self.assertEqual(row["slots"], [{
                        "row": 0, "slot": 0, "expert_id": 2, "status": "selected",
                        "file_offset": entry["file_offset"] + 2 * 32 * 32 * 4, "byte_count": 32 * 32 * 4,
                    }])
            page = moe_routing(trace, model, offset=1, limit=2)
            self.assertTrue(page["has_more"])
            self.assertEqual(page["items"], rows[1:3])

            filtered = Path(folder) / "without-ids.jsonl"
            command[command.index(str(trace))] = str(filtered)
            result = subprocess.run(
                [*command, "--filter", "ffn_moe_gate", "--filter", "ffn_moe_up", "--filter", "ffn_moe_down"],
                text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({row["omission_reason"] for row in moe_routing(filtered, model)["items"]},
                             {"routing_ids_not_persisted"})
            missing = Path(folder) / "no-sidecar.jsonl"
            command[command.index(str(filtered))] = str(missing)
            command.remove("--save-tensor-data")
            result = subprocess.run(command, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({row["omission_reason"] for row in moe_routing(missing, model)["items"]},
                             {"routing_ids_not_persisted"})


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE to enable actual native inference")
class NativeMeasurementTests(unittest.TestCase):
    def test_fixed_logit_sidecars_compare_after_reloading_a_reduced_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = write_tiny_qwen2(root / "source.gguf")
            reduced = root / "reduced.gguf"
            drop_blocks(model, reduced, [0])
            traces = [root / "ref.jsonl", root / "reduced.jsonl"]
            for source, trace in zip((model, reduced), traces):
                command = [NATIVE, "--model", str(source), "--output", str(trace), "--no-trace",
                           "--gpu-layers", "0", "--replay-token", "3", "--save-logits"]
                result = subprocess.run(command, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
            rows = compare_runs(traces[0], traces[1:])["rows"]
            legacy=[json.loads(line) for line in traces[1].read_text().splitlines()]
            legacy[0].pop("stop_at_eog")
            traces[1].write_text("".join(json.dumps(row)+"\n" for row in legacy))
            self.assertEqual(compare_runs(traces[0],traces[1:])["rows"],rows)
            legacy[0]["stop_at_eog"]=True
            traces[1].write_text("".join(json.dumps(row)+"\n" for row in legacy))
            with self.assertRaisesRegex(ValueError,"configuration differs"):compare_runs(traces[0],traces[1:])
            self.assertEqual([row["phase"] for row in rows], ["prefill", "decode"])
            self.assertEqual([row["vocab_size"] for row in rows], [260, 260])
            self.assertEqual([row["candidates"][0]["rmse"] for row in rows], [0.0, 0.0])
            with Path(f"{traces[1]}.logits.bin").open("r+b") as handle:
                handle.truncate(12)
            with self.assertRaisesRegex(ValueError, "wrong size"):
                compare_runs(traces[0], traces[1:])

    def test_untraced_replay_and_provenance_cover_both_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = write_tiny_split_llama(Path(folder))
            trace = Path(folder) / "benchmark.jsonl"
            command = [NATIVE, "--model", str(first), "--output", str(trace), "--no-trace",
                       "--gpu-layers", "0", "--replay-token", "3", "--replay-token", "76"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            events = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual([row["event"] for row in events], ["run", "measurement", "summary"])
            self.assertFalse(events[0]["tracing_enabled"])
            self.assertEqual(events[0]["tokenizer"]["model"], "llama")
            self.assertIsNone(events[1]["comparison_baseline"])
            self.assertFalse(events[1]["evaluation"]["tracing"])
            self.assertEqual(events[1]["evaluation"]["decode_tokens"], 2)
            self.assertTrue(events[1]["runtime_buffers"])
            self.assertEqual(events[-1]["node_observation_requests"], 0)
            files = run_provenance(trace)["files"]
            self.assertEqual([row["path"] for row in files], [str(first.resolve()), str(second.resolve())])
            self.assertEqual([row["sha256"] for row in files],
                             [hashlib.sha256(path.read_bytes()).hexdigest() for path in (first, second)])

            second_contents = second.read_bytes()
            command[command.index(str(trace))] = str(second)
            result = subprocess.run([*command, "--overwrite"], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must never overwrite the model or any shard", result.stderr)
            self.assertEqual(second.read_bytes(), second_contents)
            with second.open("ab") as handle:
                handle.write(b"x")
            with self.assertRaisesRegex(ValueError, "changed since inference"):
                run_provenance(trace)


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE to enable actual native inference")
@unittest.skipUnless(importlib.util.find_spec("mcp") is not None, "Optional MCP SDK is not installed")
class NativeMCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.models = base / "models"
        self.models.mkdir()
        self.work = base / "traces"
        self.model = write_tiny_llama(self.models / "synthetic-untrained.gguf")

    @asynccontextmanager
    async def session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "gguf_debugger", "mcp", "--root", str(self.models),
                  "--work", str(self.work), "--native", str(Path(NATIVE).expanduser().resolve())],
            env=env,
        )
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as client:
                await client.initialize()
                yield client

    async def call(self, client, name, arguments):
        result = await client.call_tool(name, arguments)
        self.assertFalse(result.isError, f"{name} failed: {result.content}")
        data = getattr(result, "structuredContent", None)
        if data is None:
            data = json.loads(next(item.text for item in result.content if item.type == "text"))
        self.assertIsInstance(data, dict)
        return data

    async def test_mcp_exports_single_row_prefill_with_selected_logits(self):
        model = write_tiny_moe(self.models / "projection.gguf", nonzero_ffn=True,
                               nonzero_attention=True)
        async with self.session() as client:
            tools = await client.list_tools()
            schema = next(t.inputSchema for t in tools.tools if t.name == "export_ffn_block")
            self.assertIn("output_tokens", schema["properties"])
            started = await self.call(client, "trace_start", {
                "file": model.name, "prompt": "Hello", "n_predict": 0, "ctx_size": 128,
                "filters": ["ffn_", "l_out", "result_norm"], "max_events": 512,
                "save_tensor_data": True, "save_logits": True,
            })
            for _ in range(200):
                state = await self.call(client, "job_status", {"job_id": started["job_id"]})
                if state["state"] != "running":
                    break
                await asyncio.sleep(.05)
            self.assertEqual(state["state"], "completed", state)
            bundle = await self.call(client, "export_ffn_block", {
                "job_id": started["job_id"], "file": model.name, "graph_epoch": 1,
                "block": 0, "output_tokens": [2, 3, 69],
            })
            self.assertEqual(bundle["phase"], "prefill")
            self.assertEqual(bundle["external_activation_inputs"], ["ffn_inp"])
            replay = await self.call(client, "ffn_replay", {"bundle_file": bundle["output"]})
            self.assertEqual(replay["projection"]["token_ids"], [2, 3, 69])
            self.assertLess(max(s["max_abs"] for s in replay["stages"]), 1e-5)
            self.assertEqual(json.loads(Path(replay["recording_file"]).read_text()), replay)
            edited = await self.call(client, "ffn_replay", {
                "bundle_file": bundle["output"], "gate_scale": 0,
            })
            self.assertFalse(edited["persistent_weight_edit"])
            self.assertNotEqual(edited["projection"]["logits"], replay["projection"]["logits"])
            self.assertNotEqual(edited["recording_file"], replay["recording_file"])
            self.assertEqual(json.loads(Path(edited["recording_file"]).read_text()), edited)
            direction = await self.call(client,"ffn_replay",{
                "bundle_file":bundle["output"],"margin_pairs":[[2,3]],
                "gate_deltas":{"2":[0.0]*32},"expert_ids":[2],
            })
            self.assertGreater(direction["margin_directions"][0]["l2"],0)
            summary = direction["margin_directions"][0]["experts"][0]
            self.assertNotIn("values",summary)
            full = json.loads(Path(direction["recording_file"]).read_text())
            self.assertEqual(len(full["margin_directions"][0]["experts"][0]["values"]),32)
            self.assertEqual(full["local_edit_request"]["gate_deltas"]["2"],[0.0]*32)
            adapter = await self.call(client,"model_export_gate_lora",{
                "file":model.name,"block":0,"key_vectors":{"2":[.01]*32},"gate_deltas":{"2":[.01]*32},
            })
            self.assertEqual(adapter["rank_per_expert"],1)
            loaded = await self.call(client,"trace_start",{
                "file":model.name,"prompt":"Hello","n_predict":0,"ctx_size":128,
                "adapters":[adapter["output"]],"filters":["ffn_moe_gate"],
            })
            for _ in range(200):
                loaded = await self.call(client,"job_status",{"job_id":loaded["job_id"]})
                if loaded["state"] != "running":break
                await asyncio.sleep(.05)
            self.assertEqual(loaded["state"],"completed",loaded)
            invalid = await client.call_tool("ffn_replay", {"bundle_file": bundle["output"], "backend": "invalid"})
            self.assertTrue(invalid.isError)

    async def test_mcp_refits_gate_keys_from_complete_recorded_trajectories(self):
        model=write_tiny_moe(self.models/"key-fit.gguf",nonzero_ffn=True,nonzero_attention=True,vary_embeddings=True)
        async with self.session() as client:
            adapter=await self.call(client,"model_export_gate_lora",{
                "file":model.name,"block":0,"key_vectors":{"2":[.01]*32},"gate_deltas":{"2":[.02]*32}})
            ids=[]
            for prompt,replay in (("A",None),("B","C")):
                args={"file":model.name,"prompt":prompt,"n_predict":0,"ctx_size":128,
                      "save_tensor_data":True,"filters":["ffn_norm-0","ffn_moe_topk-0"]}
                if replay:args["replay_text"]=replay
                state=await self.call(client,"trace_start",args)
                for _ in range(200):
                    state=await self.call(client,"job_status",{"job_id":state["job_id"]})
                    if state["state"]!="running":break
                    await asyncio.sleep(.05)
                self.assertEqual(state["state"],"completed",state);ids.append(state["job_id"])
            fitted=await self.call(client,"model_refit_gate_keys",{
                "file":model.name,"adapter_file":adapter["output"],"block":0,
                "edit_job_ids":[ids[0]],"preserve_job_ids":[ids[1]]})
            self.assertEqual(fitted["status"],"experimental",fitted)
            self.assertTrue(fitted["b_bitwise_unchanged"])
            full=json.loads(Path(fitted["fit_recording_file"]).read_text())
            self.assertEqual(fitted["trace_input_count"],2)
            self.assertIn("responses",full["experts"]["2"])
            self.assertNotIn("responses",fitted["experts"]["2"])
            self.assertTrue(any(r["phase"]=="decode" for r in full["experts"]["2"]["responses"]))
            loaded=await self.call(client,"trace_start",{
                "file":model.name,"prompt":"A","n_predict":0,"ctx_size":128,
                "adapters":[fitted["export"]["output"]],"filters":["ffn_moe_gate"]})
            for _ in range(200):
                loaded=await self.call(client,"job_status",{"job_id":loaded["job_id"]})
                if loaded["state"]!="running":break
                await asyncio.sleep(.05)
            self.assertEqual(loaded["state"],"completed",loaded)

    async def test_mcp_explains_signed_gate_updates_and_records_all_rows(self):
        model=write_tiny_moe(self.models/"gate-explain.gguf",nonzero_ffn=True,nonzero_attention=True,vary_embeddings=True)
        async with self.session() as client:
            tokenized=await self.call(client,"model_tokenize",{"file":model.name,"text":"B"})
            expected_rows=1+len(tokenized["token_ids"])
            adapter=await self.call(client,"model_export_gate_lora",{
                "file":model.name,"block":0,"key_vectors":{"2":[-.01]+[0.0]*31},"gate_deltas":{"2":[.02]*32}})
            rectified=await self.call(client,"model_export_gate_activation",{
                "file":model.name,"adapter_file":adapter["output"],"activation":"relu"})
            self.assertTrue(rectified["A_B_bitwise_unchanged"])
            ids=[]
            for adapters in ([],[adapter["output"]],[rectified["output"]]):
                state=await self.call(client,"trace_start",{
                    "file":model.name,"prompt":"A","n_predict":0,"ctx_size":128,"replay_text":"B",
                    "filters":["ffn_norm-0","ffn_moe_topk-0","ffn_moe_gate-0"],
                    "save_tensor_data":True,"save_logits":True,"adapters":adapters})
                for _ in range(200):
                    state=await self.call(client,"job_status",{"job_id":state["job_id"]})
                    if state["state"]!="running":break
                    await asyncio.sleep(.05)
                self.assertEqual(state["state"],"completed",state);ids.append(state["job_id"])
            result=await self.call(client,"expert_gate_explain",{
                "reference_job_id":ids[0],"candidate_job_id":ids[1],"block":0,"focus_tokens":[2,3],"limit":1})
            self.assertTrue(result["decomposition_validated"],result)
            self.assertEqual(result["total_rows"],expected_rows);self.assertEqual(len(result["rows"]),1)
            self.assertTrue(result["has_more"])
            full=json.loads(Path(result["explanation_recording_file"]).read_text())
            self.assertEqual(len(full["rows"]),expected_rows)
            self.assertLess(full["rows"][0]["experts"][0]["key_coefficient_from_f32_operands"],0)
            gated=await self.call(client,"expert_gate_explain",{
                "reference_job_id":ids[0],"candidate_job_id":ids[2],"block":0,"limit":1})
            self.assertTrue(gated["decomposition_validated"])
            self.assertEqual(gated["activation"],"relu")
            self.assertEqual(gated["rows"][0]["experts"][0]["activated_key_coefficient"],0)
            self.assertEqual(gated["rows"][0]["experts"][0]["observed_delta_l2"],0)

    async def test_debug_session_pauses_and_keeps_one_context(self):
        async with self.session() as client:
            state = await self.call(client, "debug_start", {
                "file": self.model.name, "prompt": "Hello", "max_steps": 3,
                "ctx_size": 128, "filters": ["ffn"], "max_tensor_bytes": 256,
                "timeout_seconds": 30,
            })
            job = state["job_id"]

            async def paused(step):
                for _ in range(200):
                    current = await self.call(client, "job_status", {"job_id": job})
                    if current["state"] == "paused" and current["debug"]["step"] == step:
                        return current
                    self.assertIn(current["state"], ("running", "paused"), current)
                    await asyncio.sleep(0.05)
                self.fail("Native debug process did not pause")

            first = await paused(0)
            self.assertEqual(first["debug"]["graph_epoch"], 1)
            self.assertTrue(first["debug"]["top_tokens"])
            await asyncio.sleep(0.15)
            self.assertEqual((await paused(0))["trace_bytes"], first["trace_bytes"])
            await self.call(client, "debug_step", {"job_id": job, "expected_step": 0, "token_id": 3})
            second = await paused(1)
            self.assertEqual(second["debug"]["run_id"], first["debug"]["run_id"])
            self.assertEqual(second["debug"]["graph_epoch"], 2)
            self.assertEqual(second["debug"]["next_position"], first["debug"]["next_position"] + 1)
            await self.call(client, "debug_step", {"job_id": job, "expected_step": 0, "token_id": 3})
            self.assertEqual((await paused(1))["debug"]["step"], 1)
            page = await self.call(client, "trace_events", {
                "job_id": job, "kind": "tensor", "limit": 200, "graph_epoch": 2,
            })
            self.assertTrue(all(row["graph_epoch"] == 2 for row in page["items"]))
            captured = next(row for row in page["items"] if row.get("data_file") and row["graph_epoch"] == 2)
            values = await self.call(client, "activation_read", {
                "job_id": job, "trace_index": captured["trace_index"], "count": 4,
            })
            self.assertTrue(values["values"])
            await self.call(client, "debug_step", {"job_id": job, "expected_step": 1})
            await paused(2)
            stopped = await self.call(client, "job_cancel", {"job_id": job})
            self.assertEqual(stopped["state"], "cancelled")

    async def test_mcp_weight_view_maps_live_weights_and_records_changed_activation(self):
        model=write_tiny_moe(self.models/"weight-view.gguf",nonzero_ffn=True,experts_used=2)
        digest=hashlib.sha256(model.read_bytes()).hexdigest()
        async with self.session() as client:
            state=await self.call(client,"debug_start",{"file":model.name,"prompt":"A","max_steps":0,
                "ctx_size":128,"breakpoints":["ffn_moe_up-0"],"filters":["ffn_moe_up-0"]})
            job=state["job_id"]
            async def pause(after=-1):
                for _ in range(300):
                    current=await self.call(client,"job_status",{"job_id":job})
                    if current["state"]=="paused" and current["debug"]["pause_id"]>after:return current["debug"]
                    self.assertIn(current["state"],("running","paused"),current);await asyncio.sleep(.02)
                self.fail("Weight view did not return a new pause")
            node=await pause()
            args={"job_id":job,"expert_id":2,"row_start":1,"row_count":2,"column_count":8}
            view=await self.call(client,"debug_weight_view",args)
            self.assertEqual(view["file_mapping"]["status"],"mapped")
            self.assertEqual(view["file_mapping"]["payload_bytes_read"],0)
            self.assertEqual(view["weight_view"]["original_expert_id"],2)
            self.assertEqual(len(view["weight_view"]["rows"]),2)
            self.assertTrue(Path(view["weight_recording_file"]).is_file())
            cached=await self.call(client,"debug_weight_view",{**args,"expected_pause":node["pause_id"]})
            self.assertTrue(cached["cache_hit"])
            await self.call(client,"debug_modify",{"job_id":job,"expected_pause":view["pause_id"],
                "factor":0,"expert_ids":[2],"channel_ranges":[[1,3]]})
            edited=await pause(view["pause_id"])
            changed=await self.call(client,"debug_weight_view",{**args,"expected_pause":edited["pause_id"]})
            self.assertEqual(changed["weight_view"]["activation_revision"],1)
            self.assertEqual([r["observed_output"] for r in changed["weight_view"]["rows"]],[0,0])
            self.assertEqual([r["weights"] for r in changed["weight_view"]["rows"]],
                             [r["weights"] for r in view["weight_view"]["rows"]])
            await self.call(client,"job_cancel",{"job_id":job})
        self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(),digest)

    async def test_node_breakpoints_record_edits_and_resume_with_retry_protection(self):
        model = write_tiny_moe(self.models / "moe.gguf")
        async with self.session() as client:
            state = await self.call(client, "debug_start", {
                "file": model.name, "prompt": "Hello", "max_steps": 2, "ctx_size": 128,
                "filters": ["l_out"], "breakpoints": ["ffn_moe_topk-0", "ffn_moe_gate-0"],
                "timeout_seconds": 30,
            })
            job = state["job_id"]

            async def pause(after=-1):
                for _ in range(300):
                    state = await self.call(client, "job_status", {"job_id": job})
                    if state["state"] == "paused" and state["debug"]["pause_id"] > after:
                        return state["debug"]
                    self.assertIn(state["state"], ("running", "paused"), state)
                    await asyncio.sleep(0.02)
                self.fail("Timed out waiting for a node pause")

            routing = await pause()
            self.assertEqual(routing["name"], "ffn_moe_topk-0")
            self.assertFalse(routing["editable"])
            invalid = await client.call_tool("debug_modify", {
                "job_id": job, "expected_pause": routing["pause_id"], "factor": 0,
            })
            self.assertTrue(invalid.isError)
            await self.call(client, "debug_continue", {"job_id": job, "expected_pause": routing["pause_id"]})
            gate = await pause(routing["pause_id"])
            self.assertTrue(gate["editable"])
            await self.call(client, "debug_modify", {
                "job_id": job, "expected_pause": gate["pause_id"], "factor": 0, "expert_slot": 0,
                "channel_ranges": [[0,4],[8,12]],
            })
            modified = await pause(gate["pause_id"])
            self.assertIsNone(modified["edit_error"])
            conflicting = await client.call_tool("debug_modify", {
                "job_id": job, "expected_pause": gate["pause_id"], "factor": 0,
            })
            self.assertTrue(conflicting.isError)
            repeated = await self.call(client, "debug_modify", {
                "job_id": job, "expected_pause": gate["pause_id"], "factor": 0, "expert_slot": 0,
                "channel_ranges": [[0,4],[8,12]],
            })
            self.assertTrue(repeated["command_receipt"]["retry"])
            edits = await self.call(client, "trace_events", {"job_id": job, "kind": "debug_edit"})
            self.assertEqual(len(edits["items"]), 1)
            edit = edits["items"][0]
            self.assertEqual(edit["expert_slot"], 0)
            self.assertEqual(edit["selection"]["channel_ranges"],[[0,4],[8,12]])
            self.assertEqual(edit["selection"]["matched_channels_per_vector"],8)
            tensors = await self.call(client, "trace_events", {"job_id": job, "kind": "tensor", "limit": 200})
            snapshots = [row for row in tensors["items"] if row["event_index"] in
                         (edit["before_tensor_event_index"], edit["after_tensor_event_index"])]
            self.assertEqual(len(snapshots), 2)
            self.assertTrue(all(not row["capture_partial"] and row["data_file"] for row in snapshots))
            after = next(row for row in snapshots if row["event_index"] == edit["after_tensor_event_index"])
            data = await self.call(client, "activation_read", {"job_id": job, "trace_index": after["trace_index"]})
            self.assertEqual(set(data["values"]), {0.0})
            await self.call(client, "debug_continue", {
                "job_id": job, "expected_pause": modified["pause_id"], "until_token": True,
            })
            token = await pause(modified["pause_id"])
            self.assertEqual(token["pause_kind"], "token")
            self.assertEqual(token["step"], 0)
            await self.call(client, "debug_step", {"job_id": job, "expected_step": 0, "token_id": 3})
            next_node = await pause(token["pause_id"])
            self.assertEqual(next_node["phase"], "decode")
            self.assertEqual(next_node["step"], 1)
            stopped = await self.call(client, "job_cancel", {"job_id": job})
            self.assertEqual(stopped["state"], "cancelled")
            # Breakpoints remain usable when the tensor recording budget is exhausted.
            state = await self.call(client, "debug_start", {
                "file": model.name, "prompt": "Hello", "max_steps": 1, "ctx_size": 128,
                "filters": ["l_out"], "breakpoints": ["ffn_moe_topk-0", "ffn_moe_gate-0"],
                "max_events": 1, "timeout_seconds": 30,
            })
            job = state["job_id"]
            routing = await pause()
            self.assertTrue(routing["event_cap_reached"])
            self.assertFalse(routing["editable"])
            await self.call(client, "debug_continue", {"job_id": job, "expected_pause": routing["pause_id"]})
            gate = await pause(routing["pause_id"])
            self.assertEqual(gate["name"], "ffn_moe_gate-0")
            self.assertIsNone(gate["tensor_event_index"])
            self.assertFalse(gate["editable"])
            await self.call(client, "debug_continue", {
                "job_id": job, "expected_pause": gate["pause_id"], "until_token": True,
            })
            token = await pause(gate["pause_id"])
            self.assertEqual(token["pause_kind"], "token")
            await self.call(client, "job_cancel", {"job_id": job})

    async def test_debug_compare_requires_matching_executed_tokens(self):
        async with self.session() as client:
            jobs = []
            for token in (3, 4):
                state = await self.call(client, "debug_start", {
                    "file": self.model.name, "prompt": "Hello", "max_steps": 1,
                    "ctx_size": 128, "save_logits": True, "timeout_seconds": 30,
                })
                job = state["job_id"]
                for _ in range(200):
                    state = await self.call(client, "job_status", {"job_id": job})
                    if state["state"] == "paused":
                        break
                    self.assertEqual(state["state"], "running", state)
                    await asyncio.sleep(0.02)
                self.assertEqual(state["state"], "paused")
                await self.call(client, "debug_step", {"job_id": job, "expected_step": 0, "token_id": token})
                for _ in range(200):
                    state = await self.call(client, "job_status", {"job_id": job})
                    if state["state"] == "completed":
                        break
                    self.assertEqual(state["state"], "running", state)
                    await asyncio.sleep(0.02)
                self.assertEqual(state["state"], "completed")
                jobs.append(job)
            compared = await self.call(client, "debug_compare", {
                "reference_job_id": jobs[0], "candidate_job_id": jobs[0],
            })
            self.assertEqual(len(compared["rows"]), 2)
            self.assertEqual(compared["rows"][1]["candidates"][0]["rmse"], 0)
            animation = await self.call(client, "trace_animation", {
                "job_id": jobs[0], "reference_job_id": jobs[0], "max_events": 100,
            })
            self.assertEqual(animation["format"], "HTML")
            output = Path(animation["output"])
            self.assertEqual(output.parent, self.work.resolve())
            self.assertTrue(output.read_text().startswith("<!doctype html>"))
            self.assertIn('"comparison"', output.read_text())
            with urlopen(animation["preview_url"], timeout=3) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), output.read_bytes())
            with self.assertRaises(HTTPError) as missing:
                urlopen(animation["preview_url"].replace("/replay", "/other"), timeout=3)
            self.assertEqual(missing.exception.code, 404)
            rejected = await client.call_tool("debug_compare", {
                "reference_job_id": jobs[0], "candidate_job_id": jobs[1],
            })
            self.assertTrue(rejected.isError)

    async def test_native_capture_persists_values_and_reopens_after_server_restart(self):
        async def exercise():
            original_hash = hashlib.sha256(self.model.read_bytes()).hexdigest()
            async with self.session() as client:
                state = await self.call(client, "trace_start", {
                    "file": self.model.name, "prompt": "Hello", "n_predict": 3,
                    "ctx_size": 128, "gpu_layers": 0, "threads": 2,
                    "filters": ["l_out"], "save_tensor_data": True,
                    "max_tensor_bytes": 256, "max_total_bytes": 1000,
                    "max_events": 30, "timeout_seconds": 25,
                })
                job_id = state["job_id"]
                deadline = asyncio.get_running_loop().time() + 30
                while state["state"] == "running" and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.1)
                    state = await self.call(client, "job_status", {"job_id": job_id})
                self.assertEqual(state["state"], "completed", state)
                self.assertEqual(state["returncode"], 0)
                self.assertGreater(state["trace_bytes"], 0)

                summary = await self.call(client, "trace_summary", {"job_id": job_id})
                self.assertGreater(summary["counts"].get("tensor", 0), 0)
                self.assertGreater(summary["counts"].get("token", 0), 0)
                page = await self.call(client, "trace_events", {
                    "job_id": job_id, "kind": "tensor", "limit": 30,
                })
                self.assertTrue(page["items"])
                stored = [event for event in page["items"] if event.get("data_file")]
                self.assertTrue(stored, "Native execution did not persist an activation payload")
                self.assertLessEqual(sum(event["captured_bytes"] for event in stored), 1000)
                for event in stored:
                    sample = await self.call(client, "activation_read", {
                        "job_id": job_id, "trace_index": event["trace_index"], "count": 8,
                    })
                    self.assertTrue(sample["values"])
                    if event.get("samples"):
                        self.assertEqual(sample["values"][:len(event["samples"])], event["samples"])
                trace_path = Path(state["trace_path"])
                self.assertTrue(trace_path.is_file())
                self.assertGreater(Path(str(trace_path) + ".data.bin").stat().st_size, 0)
                saved_index = stored[0]["trace_index"]

            # A new process has no knowledge of the first process's job registry.
            async with self.session() as client:
                opened = await self.call(client, "trace_open", {"file": trace_path.name})
                self.assertEqual(opened["state"], "recorded")
                reopened = await self.call(client, "trace_summary", {"job_id": opened["job_id"]})
                self.assertEqual(reopened["counts"], summary["counts"])
                sample = await self.call(client, "activation_read", {
                    "job_id": opened["job_id"], "trace_index": saved_index, "count": 1,
                })
                self.assertEqual(len(sample["values"]), 1)
            self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(), original_hash)

        await asyncio.wait_for(exercise(), timeout=45)


if __name__ == "__main__":
    unittest.main()
