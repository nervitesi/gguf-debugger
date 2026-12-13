"""Oracle/split integrity and real, persistent model-edit execution."""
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
import time
import unittest

from fixture_gguf import write_tiny_moe
from gguf_debugger.editing import completion_diagnosis, fit_readout_edit
from gguf_debugger.jobs import TraceJobs
from gguf_debugger.laboratory import Laboratory, multiplication_case, grade, tokenize, answer_metrics
from gguf_debugger.reader import GGUF
from gguf_debugger.readout import explain_readout
from gguf_debugger.merge import merge_readout
from gguf_debugger.path_model import export_path_model
from gguf_debugger.coverage import plan_path_model
from gguf_debugger.routing import moe_routing
from gguf_debugger.provenance import run_provenance

NATIVE = os.environ.get("GGUF_DEBUG_NATIVE")


class LaboratoryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.jobs = TraceJobs(None, self.root/"work")
        self.lab = Laboratory(self.root/"labs", self.jobs, [self.root])
        self.addCleanup(self.lab.close); self.addCleanup(self.jobs.close)
        self.lab_id = self.lab.create("Independent verifier tests")["lab_id"]

    def test_integer_oracle_rejects_wrong_math_and_freezes_cases(self):
        case = multiplication_case(8, 6, "edit")
        self.assertEqual(case["expected"], "48")
        self.assertTrue(grade(case, " 48\n"))
        self.assertFalse(grade(case, "56")); self.assertFalse(grade(case, "The answer is 48"))
        bad = dict(case, expected="56")
        with self.assertRaisesRegex(ValueError, "independent oracle"): self.lab.add_case(self.lab_id, bad)
        self.lab.add_case(self.lab_id, case)
        self.lab.freeze(self.lab_id)
        with self.assertRaisesRegex(ValueError, "Frozen"): self.lab.add_case(self.lab_id, multiplication_case(9, 8, "holdout"))

    def test_reversed_operands_cannot_leak_into_holdout(self):
        self.lab.add_case(self.lab_id, multiplication_case(7, 6, "edit"))
        self.lab.add_case(self.lab_id, multiplication_case(6, 7, "holdout"))
        with self.assertRaisesRegex(ValueError, "semantic groups"): self.lab.freeze(self.lab_id)

    def test_number_value_metric_does_not_relabel_the_frozen_integer_contract(self):
        case = multiplication_case(7,6,"development")
        for value in ("42.0","4.2e1","+42.000"):
            score = answer_metrics(case,value)
            self.assertTrue(score["numeric_only_correct"])
            self.assertFalse(score["primary_correct"])
            self.assertFalse(grade(case,value))
        for value in ("The answer is 42","42 + 0","NaN","Infinity","42e1000","42.00000000000000000001"):
            self.assertFalse(answer_metrics(case,value)["numeric_only_correct"])
        self.assertTrue(answer_metrics(case,"42")["primary_correct"])

    def test_numeric_contract_and_reference_completion_are_frozen_and_oracle_checked(self):
        case = multiplication_case(7,6,"preserve",output_contract="number",completion="42.0")
        self.assertEqual(case["expected"],"42")
        self.assertTrue(grade(case,"4.2e1"))
        self.assertTrue(answer_metrics(case,"42.0")["format_valid"])
        self.assertFalse(grade(case,"The answer is 42"))
        self.assertFalse(grade(case,"42.00000000000000001"))
        with self.assertRaisesRegex(ValueError,"independent oracle"):
            multiplication_case(7,6,"preserve",output_contract="number",completion="43.0")
        with self.assertRaisesRegex(ValueError,"Completion"):
            self.lab.add_case(self.lab_id,dict(case,completion="43.0"))
        with self.assertRaisesRegex(ValueError,"Completion"):
            self.lab.add_case(self.lab_id,dict(case,completion=None))
        self.lab.add_case(self.lab_id,case);self.lab.freeze(self.lab_id)
        recorded=self.lab.info(self.lab_id)["cases"][0]
        self.assertEqual(recorded["verifier"],"number")
        self.assertEqual(recorded["completion"],"42.0")

    def test_frozen_dataset_tampering_and_path_escape_are_rejected(self):
        self.lab.add_case(self.lab_id, {"id": "c", "prompt": "Hi", "expected": "A", "split": "edit",
                          "group": "one", "verifier": "exact", "oracle": {"kind": "human", "verified_by": "test fixture"}})
        self.lab.freeze(self.lab_id)
        path = self.root/"labs"/self.lab_id/"dataset.json"
        value = json.loads(path.read_text()); value["cases"][0]["expected"] = "B"; path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "altered"): self.lab.info(self.lab_id)
        with self.assertRaises(ValueError): self.lab.info("../../outside")

    def test_candidate_versions_reject_changed_weights(self):
        model = write_tiny_moe(self.root/"model.gguf")
        self.lab.register(self.lab_id, "base", model)
        with self.assertRaisesRegex(ValueError, "immutable"): self.lab.register(self.lab_id, "base", model)
        with model.open("r+b") as file: file.seek(-4, 2); file.write(struct.pack("<f", 2))
        with self.assertRaisesRegex(ValueError, "changed"): self.lab._candidate(self.lab_id, "base")

    def test_split_selection_cannot_collect_final_cases_or_drop_fitting_constraints(self):
        with self.assertRaisesRegex(ValueError, "Holdout selection"):
            self.lab.start(self.lab_id, ["base"], splits=["holdout"])
        with self.assertRaisesRegex(ValueError, "all edit/preserve"):
            self.lab.start(self.lab_id, ["base"], mode="collect", splits=["edit"])
        with self.assertRaisesRegex(ValueError, "Holdout routes"):
            self.lab.start(self.lab_id, ["base"], mode="route", include_holdout=True)


@unittest.skipUnless(NATIVE, "Set GGUF_DEBUG_NATIVE for actual native model editing")
class PersistentReadoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = write_tiny_moe(self.root/"untrained.gguf", nonzero_ffn=True, nonzero_attention=True)
        self.target = tokenize(NATIVE, self.model, "A")["token_ids"][0]
        # Distinct token embeddings provide independent prefill/decode feature states.
        with GGUF(self.model) as model: embedding = model.tensor("token_embd.weight")
        with self.model.open("r+b") as file:
            file.seek(embedding["file_offset"]+self.target*32*4)
            file.write(struct.pack("<32f", .5, 1, -.3, *([0]*29)))
        self.base_hash = hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.trace = self.root/"fit.jsonl"
        result = self.native(self.trace, replay=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.adapter = self.root/"edit.gguf"

    def native(self, trace, replay=False, adapter=None, extra=()):
        cmd = [NATIVE, "--model", str(self.model), "--prompt", "Hi", "--output", str(trace), "--ctx-size", "128", "--gpu-layers", "0"]
        if replay: cmd += ["--replay-text", "A", "--no-replay-compare", "--filter", "result_norm", "--save-tensor-data", "--save-logits"]
        else: cmd += ["--n-predict", "3", "--no-trace"]
        if adapter: cmd += ["--lora", str(adapter)]
        return subprocess.run([*cmd, *extra], capture_output=True, text=True, timeout=30)

    def test_persistent_weight_edit_corrects_free_generation_after_reload(self):
        diagnosis = completion_diagnosis(self.trace)
        self.assertEqual(diagnosis["first_divergence"], 0)
        report = fit_readout_edit([self.trace], [], self.adapter)
        self.assertEqual(report["status"], "experimental")
        self.assertLess(report["bytes"], 10000)
        for name in ("first", "reload"):
            path = self.root/(name+".jsonl"); result = self.native(path, adapter=self.adapter)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual("".join(r["piece"] for r in rows if r["event"] == "token" and not r["is_eog"]).strip(), "A")
            self.assertEqual(rows[-1]["stop_reason"], "eog")
            self.assertEqual(len(rows[0]["adapter_files"]), 1)
            provenance = run_provenance(path)
            self.assertEqual(provenance["adapters"][0]["sha256"], hashlib.sha256(self.adapter.read_bytes()).hexdigest())
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(), self.base_hash)

    def test_merged_weights_match_adapter_logits_and_generate_after_reload_on_both_backends(self):
        fit_readout_edit([self.trace],[],self.adapter)
        merged=self.root/"standalone.gguf"
        result=merge_readout(self.model,self.adapter,merged,Path(NATIVE).with_name("gguf-merge-readout"))
        self.assertEqual(result["head"]["max_abs_weight_rounding"],0)
        for gpu in (0,99):
            adapted=self.root/f"lora-{gpu}.jsonl"
            r=self.native(adapted,replay=True,adapter=self.adapter,extra=["--gpu-layers",str(gpu)])
            self.assertEqual(r.returncode,0,r.stderr)
            self.model=merged
            saved=self.root/f"merged-{gpu}.jsonl"
            r=self.native(saved,replay=True,extra=["--gpu-layers",str(gpu)])
            self.assertEqual(r.returncode,0,r.stderr)
            # Three full-vocabulary rows, compared without requiring the same source file.
            from gguf_debugger.logits import _read_index, _read_row
            left,right=_read_index(adapted),_read_index(saved)
            with left[3].open("rb") as a,right[3].open("rb") as b:
                for _ in left[2]:
                    av=_read_row(a,left[1]["tokenizer"]["vocab_size"],left[1]["tensor_data_byte_order"])
                    bv=_read_row(b,right[1]["tokenizer"]["vocab_size"],right[1]["tensor_data_byte_order"])
                    self.assertLess(max(abs(x-y) for x,y in zip(av,bv)),1e-4)
            free=self.root/f"standalone-free-{gpu}.jsonl"
            r=self.native(free,extra=["--gpu-layers",str(gpu)])
            self.assertEqual(r.returncode,0,r.stderr)
            rows=[json.loads(line) for line in free.read_text().splitlines()]
            self.assertEqual("".join(e["piece"] for e in rows if e["event"]=="token" and not e["is_eog"]).strip(),"A")
            self.assertEqual(rows[0]["adapter_files"],[])
            self.model=self.root/"untrained.gguf"
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.base_hash)

    def test_divergent_policy_does_not_modify_a_correct_conditional_eos(self):
        with GGUF(self.model) as model: head=model.tensor("output.weight")
        with self.model.open("r+b") as file:
            file.seek(head["file_offset"]+2*32*4);file.write(struct.pack("<32f",.1,*([0]*31)))
        trace=self.root/"correct-eos.jsonl"
        command=[NATIVE,"--model",str(self.model),"--prompt","Hi","--output",str(trace),"--gpu-layers","0",
                 "--ctx-size","128","--n-predict","0","--filter","result_norm","--save-logits","--save-tensor-data"]
        result=subprocess.run(command,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        diagnosis=completion_diagnosis(trace)
        self.assertIsNone(diagnosis["first_divergence"])
        self.assertLess(diagnosis["rows"][0]["target_margin"],2)
        untouched=self.root/"unnecessary.gguf"
        result=fit_readout_edit([trace],[],untouched,edit_policy="divergent")
        self.assertEqual(result["status"],"no_edit_needed")
        self.assertFalse(untouched.exists())
        changed=fit_readout_edit([trace],[],self.root/"margin.gguf")
        self.assertEqual(changed["rank"],1)

    def test_partial_hidden_states_and_mutated_adapters_are_rejected(self):
        fit_readout_edit([self.trace], [], self.adapter)
        recorded = self.root/"adapted.jsonl"; result = self.native(recorded, replay=True, adapter=self.adapter)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(completion_diagnosis(recorded)["trace"], str(recorded.resolve()))
        with self.adapter.open("ab") as file: file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Adapter changed"): completion_diagnosis(recorded)
        rows = [json.loads(line) for line in self.trace.read_text().splitlines()]
        next(r for r in rows if r.get("name") == "result_norm")["capture_partial"] = True
        self.trace.write_text("".join(json.dumps(row)+"\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "Complete single-row"): fit_readout_edit([self.trace], [], self.root/"invalid.gguf")

    def test_explained_readout_reconstructs_logits_and_rejects_changed_hidden_states(self):
        fitted = fit_readout_edit([self.trace], [], self.adapter)
        adapted = self.root/"explained.jsonl"
        result = self.native(adapted, replay=True, adapter=self.adapter)
        self.assertEqual(result.returncode,0,result.stderr)
        explanation = explain_readout(self.trace,adapted)
        self.assertTrue(explanation["decomposition_validated"],explanation)
        self.assertEqual(len(explanation["column_sources"]),fitted["rank"])
        self.assertEqual(len(explanation["rows"]),3)
        rows = [json.loads(line) for line in adapted.read_text().splitlines()]
        event = next(row for row in rows if row.get("name") == "result_norm")
        with Path(str(adapted)+".data.bin").open("r+b") as file:
            file.seek(event["data_offset_bytes"]); value=struct.unpack("<f",file.read(4))[0]
            file.seek(event["data_offset_bytes"]); file.write(struct.pack("<f",value+.25))
        with self.assertRaisesRegex(ValueError,"Identical complete final hidden states"):
            explain_readout(self.trace,adapted)

    def test_adapter_cannot_be_overwritten_by_trace_output(self):
        fit_readout_edit([self.trace], [], self.adapter)
        before = self.adapter.read_bytes()
        result = self.native(self.adapter, adapter=self.adapter, extra=["--overwrite"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("overwrite an adapter", result.stderr)
        self.assertEqual(self.adapter.read_bytes(), before)

    def test_persistent_repair_runs_on_compact_weights_and_lab_dispatches_directly(self):
        fit_readout_edit([self.trace], [], self.adapter)
        routes = self.root/"routing.jsonl"
        result = self.native(routes, replay=True, extra=["--filter", "ffn_moe_topk"])
        self.assertEqual(result.returncode, 0, result.stderr)
        compact = self.root/"compact.gguf"
        export_path_model([routes], self.model, compact)
        self.assertEqual(tokenize(NATIVE, compact, "A")["token_ids"], tokenize(NATIVE, self.model, "A")["token_ids"])
        jobs = TraceJobs(str(Path(NATIVE).resolve()), self.root/"work")
        lab = Laboratory(self.root/"labs", jobs, [self.root])
        try:
            lid = lab.create("Compact persistent repair")["lab_id"]
            lab.add_case(lid, {"id": "edit", "prompt": "Hi", "expected": "A", "split": "edit", "group": "one",
                              "verifier": "exact", "oracle": {"kind": "human", "verified_by": "untrained fixture contract"}})
            lab.freeze(lid)
            registered = lab.register(lid, "compact-repaired", compact, [self.adapter])
            lab.register(lid, "full-repaired", self.model, [self.adapter])
            self.assertTrue(registered["compact_path"])
            started = lab.start(lid, ["full-repaired", "compact-repaired"], ctx_size=128, n_predict=3,
                                repeats=3, paired_order_seed=7)
            for _ in range(500):
                state = lab.status(lid, started["run_id"])
                if state["state"] != "running": break
                time.sleep(.01)
            self.assertEqual(state["state"], "completed", state)
            self.assertTrue(all(r["result"] == "correct" for r in state["records"]), state)
            self.assertEqual(len(state["records"]), 6)
            for i in range(0, 6, 2):
                pair = state["records"][i:i+2]
                self.assertEqual(pair[0]["repeat"], pair[1]["repeat"])
                self.assertEqual({r["candidate"] for r in pair}, {"full-repaired", "compact-repaired"})
            record = next(r for r in state["records"] if r["candidate"] == "compact-repaired")
            self.assertIsNotNone(record["metrics"]["runtime_buffers"])
            with Path(record["trace"]).open() as file: run = json.loads(next(file))
            self.assertTrue(run["compact_path_execution"])
            self.assertTrue(run["path_guard_enabled"])
            self.assertTrue(run["adapter_files"])
        finally: lab.close(); jobs.close()
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(), self.base_hash)

    def test_free_generation_routes_keep_adapter_provenance_and_do_not_collect_holdout(self):
        fit_readout_edit([self.trace], [], self.adapter)
        jobs = TraceJobs(str(Path(NATIVE).resolve()), self.root/"work")
        lab = Laboratory(self.root/"labs", jobs, [self.root])
        try:
            lid = lab.create("Free-answer route coverage")["lab_id"]
            for cid, prompt, expected, split in [("edit", "Hi", "A", "edit"), ("final", "Bye", "B", "holdout")]:
                lab.add_case(lid, {"id":cid, "prompt":prompt, "expected":expected, "split":split, "group":cid,
                                  "verifier":"exact", "oracle":{"kind":"human", "verified_by":"untrained fixture contract"}})
            lab.freeze(lid); lab.register(lid, "edited", self.model, [self.adapter])
            started = lab.start(lid, ["edited"], mode="route", n_predict=3)
            for _ in range(500):
                state = lab.status(lid, started["run_id"])
                if state["state"] != "running": break
                time.sleep(.01)
            self.assertEqual(state["state"], "completed", state)
            self.assertEqual([r["case_id"] for r in state["records"]], ["edit"])
            record = state["records"][0]
            self.assertEqual(record["result"], "correct")
            self.assertTrue(record["metrics"]["tracing"])
            with Path(record["trace"]).open() as file: run = json.loads(next(file))
            self.assertEqual(run["sampling"], "greedy_argmax")
            self.assertEqual(run["replay_token_ids"], [])
            self.assertTrue(run["save_tensor_data"])
            planned = plan_path_model([record["trace"]], self.model)
            self.assertFalse(planned["directly_exportable_traces"])
            self.assertEqual(len(planned["adapted_trace_runs"]), 1)
            with self.adapter.open("ab") as file: file.write(b"modified")
            with self.assertRaisesRegex(ValueError, "Adapter changed"):
                plan_path_model([record["trace"]], self.model)
        finally: lab.close(); jobs.close()

    def test_causal_sweep_has_a_fresh_control_and_does_not_change_weights(self):
        jobs = TraceJobs(str(Path(NATIVE).resolve()), self.root/"work")
        lab = Laboratory(self.root/"labs", jobs, [self.root])
        try:
            lid = lab.create("Causal fixture")["lab_id"]
            case = {"id": "edit", "prompt": "Hi", "expected": "A", "split": "edit", "group": "one",
                    "verifier": "exact", "oracle": {"kind": "human", "verified_by": "fixture"}}
            lab.add_case(lid, case); lab.freeze(lid); lab.register(lid, "base", self.model)
            started = lab.causal_start(lid, "base", "edit", 0, [0], [None])
            for _ in range(300):
                state = lab.status(lid, started["run_id"])
                if state["state"] != "running": break
                time.sleep(.01)
            self.assertEqual(state["state"], "completed", state)
            self.assertEqual(len(state["records"]), 2)
            self.assertTrue(all(r["result"] == "measured" for r in state["records"]))
            self.assertEqual(state["records"][0]["margin_delta"], 0)
            for record in state["records"]:
                events = [json.loads(line) for line in Path(record["trace"]).read_text().splitlines()]
                self.assertTrue(any(e["event"] == "debug_edit" for e in events))
                self.assertFalse(any(e["event"] == "token" for e in events))
                routed = moe_routing(record["trace"], self.model)
                self.assertTrue(routed["items"])
                self.assertTrue(all(row.get("omission_reason") is None for row in routed["items"]))
            self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(), self.base_hash)
        finally: lab.close(); jobs.close()

    def test_complete_answer_causal_decode_uses_greedy_prefixes_and_verified_controls(self):
        fit_readout_edit([self.trace],[],self.adapter)
        jobs=TraceJobs(str(Path(NATIVE).resolve()),self.root/"sequence-work")
        lab=Laboratory(self.root/"sequence-labs",jobs,[self.root])
        try:
            lid=lab.create("Full answer causal controls")["lab_id"]
            for cid,split in [("known","edit"),("final","holdout")]:
                lab.add_case(lid,{"id":cid,"prompt":"Hi" if split=="edit" else "Bye","expected":"A","split":split,"group":cid,
                                 "verifier":"exact","oracle":{"kind":"human","verified_by":"untrained fixture"}})
            lab.freeze(lid);lab.register(lid,"corrected",self.model,[self.adapter])
            with self.assertRaisesRegex(ValueError,"holdout"):
                lab.causal_decode_start(lid,"corrected","final",[0],[0,1],[0])
            for gpu in (0,99):
                started=lab.causal_decode_start(lid,"corrected","known",[0],[0,1],[.99,0],gpu_layers=gpu,n_predict=6)
                for _ in range(1000):
                    state=lab.status(lid,started["run_id"])
                    if state["state"]!="running":break
                    time.sleep(.01)
                self.assertEqual(state["state"],"completed",state)
                self.assertTrue(state["controls_validated"],state)
                self.assertEqual(len(state["records"]),4)
                base,identity,edited,early_end=state["records"]
                self.assertTrue(base["answer_correct"]);self.assertEqual(base["token_ids"],identity["token_ids"])
                self.assertTrue(identity["common_prefix_effect"]["all_inputs_match"])
                self.assertEqual({a["step"] for a in edited["actions"]},{0,1})
                self.assertEqual(edited["unreached"],[])
                self.assertGreater(max(r["max_abs_logit_delta"] for r in edited["common_prefix_effect"]["rows"]),0)
                self.assertNotEqual(edited["result"],"failed",edited)
                self.assertEqual(early_end["result"],"not_reached")
                self.assertEqual({e["step"] for e in early_end["edits"]},{0})
                for record in state["records"]:
                    events=[json.loads(line) for line in Path(record["trace"]).read_text().splitlines()]
                    tokens=[e for e in events if e["event"]=="token"]
                    self.assertTrue(all(e["selection"]=="greedy" for e in tokens))
                    self.assertEqual(len(tokens),len({e["position"] for e in tokens}))
                    self.assertEqual(events[0]["replay_token_ids"],[])
                    self.assertTrue(events[0]["stop_at_eog"])
                    if record["answer_complete"]:self.assertTrue(tokens[-1]["is_eog"])
                    self.assertTrue(all(e["step"] in (0,1) for e in record["edits"]))
                    for edit in record["edits"]:
                        self.assertIn("before_tensor_event_index",edit);self.assertIn("after_tensor_event_index",edit)
                self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.base_hash)
        finally:lab.close();jobs.close()

    def test_used_holdout_cannot_select_a_different_candidate_set(self):
        fit_readout_edit([self.trace], [], self.adapter)
        jobs = TraceJobs(str(Path(NATIVE).resolve()), self.root/"work")
        lab = Laboratory(self.root/"labs", jobs, [self.root])
        try:
            lid = lab.create("Final test barrier")["lab_id"]
            for name, split, prompt in (("fit", "edit", "Hi"), ("final", "holdout", "Bye")):
                lab.add_case(lid, {"id": name, "prompt": prompt, "expected": "A", "split": split, "group": name,
                    "verifier": "exact", "oracle": {"kind": "human", "verified_by": "fixture"}})
            lab.freeze(lid); lab.register(lid, "base", self.model); lab.register(lid, "edited", self.model, [self.adapter])
            started = lab.start(lid, ["base"], include_holdout=True, n_predict=1)
            for _ in range(300):
                state = lab.status(lid, started["run_id"])
                if state["state"] != "running": break
                time.sleep(.01)
            self.assertEqual(state["state"], "completed", state)
            claim_path = self.root/"labs"/lid/"holdout-claim.json"
            legacy = json.loads(claim_path.read_text()); legacy.pop("generation_config")
            claim_path.write_text(json.dumps(legacy))
            replay = lab.start(lid, ["base"], include_holdout=True, n_predict=1)
            for _ in range(300):
                state = lab.status(lid, replay["run_id"])
                if state["state"] != "running": break
                time.sleep(.01)
            self.assertEqual(state["state"], "completed", state)
            self.assertEqual(json.loads(claim_path.read_text())["generation_config"]["n_predict"], 1)
            with self.assertRaisesRegex(ValueError, "generation settings are frozen"):
                lab.start(lid, ["base"], include_holdout=True, n_predict=2)
            with self.assertRaisesRegex(ValueError, "Holdout already consumed"):
                lab.start(lid, ["base", "edited"], include_holdout=True)
        finally: lab.close(); jobs.close()

    def test_lab_cancel_stops_remaining_native_trials_and_persists_state(self):
        jobs = TraceJobs(str(Path(NATIVE).resolve()), self.root/"work")
        lab = Laboratory(self.root/"labs", jobs, [self.root])
        try:
            lid = lab.create("Cancellation")["lab_id"]
            for i in range(20):
                lab.add_case(lid, {"id": "c"+str(i), "prompt": "Hi "+str(i), "expected": "A", "split": "edit",
                    "group": "g"+str(i), "verifier": "exact", "oracle": {"kind": "human", "verified_by": "fixture"}})
            lab.freeze(lid); lab.register(lid, "base", self.model)
            started = lab.start(lid, ["base"], repeats=3)
            lab.cancel(started["run_id"])
            for _ in range(400):
                state = lab.status(lid, started["run_id"])
                if state["state"] != "running": break
                time.sleep(.01)
            self.assertEqual(state["state"], "cancelled", state)
            self.assertLess(state["completed"], state["total"])
            self.assertTrue(all(jobs.status(j)["state"] not in ("running", "paused") for j in jobs.jobs))
        finally: lab.close(); jobs.close()

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "Install optional MCP package")
    def test_real_mcp_lab_run_fit_reload_and_compare(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def exercise():
            params = StdioServerParameters(command=sys.executable,
                args=["-m", "gguf_debugger", "mcp", "--root", str(self.root), "--work", str(self.root/"work"), "--native", str(Path(NATIVE).resolve())])
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as client:
                    await client.initialize()
                    async def call(name, args):
                        result = await client.call_tool(name, args)
                        self.assertFalse(result.isError, f"{name}: {result.content}")
                        return result.structuredContent or json.loads(next(c.text for c in result.content if c.type == "text"))
                    tokenized = await call("model_tokenize", {"file": self.model.name, "text": "A"})
                    self.assertEqual(tokenized["token_ids"][0], self.target)
                    lab = (await call("lab_create", {"name": "Native adapter integration"}))["lab_id"]
                    await call("lab_add_exact", {"lab_id": lab, "prompt": "Hi", "expected": "A", "split": "edit", "group": "fixture", "verified_by": "untrained fixture test"})
                    await call("lab_freeze", {"lab_id": lab})
                    await call("lab_candidate_register", {"lab_id": lab, "name": "base", "file": self.model.name})
                    async def wait(started):
                        for _ in range(300):
                            state = await call("lab_status", {"lab_id": lab, "run_id": started["run_id"], "limit": 1})
                            if state["state"] != "running":
                                self.assertEqual(state["state"], "completed", state); return state
                            await asyncio.sleep(.01)
                        self.fail("Laboratory job did not finish")
                    await wait(await call("lab_run", {"lab_id": lab, "candidates": ["base"]}))
                    collected = await wait(await call("lab_run", {"lab_id": lab, "candidates": ["base"], "mode": "collect"}))
                    diagnosed = await call("completion_diagnose", {"job_id": collected["records"][0]["job_id"]})
                    self.assertEqual(diagnosed["first_divergence"], 0)
                    packed = await call("path_model_export", {"job_ids":[collected["records"][0]["job_id"]], "file":self.model.name})
                    saved = self.root/"saved-pool.gguf"
                    Path(packed["output"]).rename(saved)
                    planned = await call("path_model_plan", {"job_ids":[collected["records"][0]["job_id"]],
                        "file":self.model.name,"initial_file":str(saved)})
                    self.assertEqual(planned["additional_expert_bytes"], 0)
                    self.assertTrue(planned["steps"][0]["covered_by_initial"])
                    fitted = await call("lab_fit_readout", {"lab_id": lab, "collection_id": collected["run_id"],"edit_policy":"divergent"})
                    self.assertEqual(fitted["hyperparameters"]["edit_policy"],"divergent")
                    adapted = await call("trace_start", {"file":self.model.name,"prompt":"Hi","n_predict":0,
                        "ctx_size":128,"replay_text":"A","save_logits":True,"save_tensor_data":True,
                        "filters":["result_norm","ffn_moe_topk"],"max_events":4096,"max_total_bytes":4194304,
                        "adapters":[fitted["output"]]})
                    for _ in range(300):
                        status = await call("job_status",{"job_id":adapted["job_id"]})
                        if status["state"] != "running": break
                        await asyncio.sleep(.01)
                    self.assertEqual(status["state"],"completed",status)
                    explained = await call("readout_explain",{"reference_job_id":collected["records"][0]["job_id"],
                        "candidate_job_id":adapted["job_id"],"limit":1})
                    self.assertTrue(explained["decomposition_validated"])
                    self.assertTrue(explained["has_more"])
                    await call("lab_candidate_register", {"lab_id": lab, "name": "edited", "file": self.model.name, "adapters": [fitted["output"]]})
                    merged=await call("model_merge_readout",{"file":self.model.name,"adapter_file":fitted["output"]})
                    self.assertTrue(Path(merged["output"]).is_file())
                    await call("lab_candidate_register",{"lab_id":lab,"name":"merged","file":merged["output"]})
                    standalone=await wait(await call("lab_run",{"lab_id":lab,"candidates":["merged"],"splits":["edit"]}))
                    self.assertEqual(standalone["records"][0]["result"],"correct")
                    case=(await call("lab_info",{"lab_id":lab}))["cases"][0]
                    causal=await wait(await call("lab_causal_decode",{"lab_id":lab,"candidate":"edited","case_id":case["id"],
                        "blocks":[0],"steps":[0,1],"factors":[.99],"n_predict":6,"expert_groups":[[2],[0]]}))
                    self.assertTrue(causal["controls_validated"])
                    page=await call("lab_status",{"lab_id":lab,"run_id":causal["run_id"],"offset":2,"limit":1})
                    self.assertEqual({a["step"] for a in page["records"][0]["actions"]},{0,1})
                    absent=await call("lab_status",{"lab_id":lab,"run_id":causal["run_id"],"offset":3,"limit":1})
                    self.assertEqual(absent["records"][0]["result"],"not_reached")
                    self.assertEqual(absent["records"][0]["edits"],[])
                    if sys.platform=="darwin":
                        scaled=await call("model_scale_experts",{"file":self.model.name,"block":0,"expert_ids":[2]})
                        self.assertTrue(Path(scaled["output"]).is_file())
                        self.assertEqual(scaled["audit"]["max_abs_scale_error"],0)
                    evaluated = await wait(await call("lab_run", {"lab_id": lab, "candidates": ["base", "edited"], "paired_order_seed": 11, "splits": ["edit"]}))
                    self.assertEqual(evaluated["config"]["paired_order_seed"], 11)
                    self.assertEqual(evaluated["config"]["splits"], ["edit"])
                    compared = await call("lab_compare", {"lab_id": lab, "run_id": evaluated["run_id"], "reference": "base", "candidate": "edited"})
                    self.assertEqual(len(compared["corrections"]), 1)
                    self.assertFalse(compared["automatic_promotion"])
                    self.assertTrue(evaluated["has_more"])
                    numeric=(await call("lab_create",{"name":"Numeric completion contract"}))["lab_id"]
                    await call("lab_add_multiplication",{"lab_id":numeric,"left":7,"right":6,"split":"edit",
                        "output_contract":"number","completion":"42.0"})
                    await call("lab_freeze",{"lab_id":numeric})
                    await call("lab_candidate_register",{"lab_id":numeric,"name":"base","file":self.model.name})
                    started=await call("lab_run",{"lab_id":numeric,"candidates":["base"],"mode":"collect","ctx_size":512})
                    for _ in range(300):
                        state=await call("lab_status",{"lab_id":numeric,"run_id":started["run_id"]})
                        if state["state"]!="running":break
                        await asyncio.sleep(.01)
                    self.assertEqual(state["state"],"completed",state)
                    record=state["records"][0]
                    self.assertEqual(record["result"],"collected",record)
                    self.assertEqual(record["completion"],"42.0")
                    self.assertEqual(record["expected"],"42")
                    with Path(record["trace"]).open() as file:run=json.loads(next(file))
                    self.assertEqual(run["replay_token_ids"],tokenize(NATIVE,self.model,"42.0")["token_ids"])
        asyncio.run(exercise())
