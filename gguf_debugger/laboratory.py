"""A local research ledger with independent oracles and bounded native trials."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import re
import random
import shutil
import statistics
import subprocess
import threading
import uuid

from .editing import completion_diagnosis, fit_readout_edit
from .jobs import TraceJobs
from .logits import _read_index, _read_row
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events

SPLITS = {"edit", "preserve", "development", "holdout"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _atomic(path, value):
    temporary = path.with_name("."+path.name+"."+uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.flush(); os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _number(text):
    if not isinstance(text,str): return None
    text = text.strip()
    if len(text) > 512 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?",text): return None
    try: return Decimal(text)
    except InvalidOperation: return None


def multiplication_case(left, right, split, variant="standard", output_contract="integer", completion=None):
    if any(isinstance(v, bool) or not isinstance(v, int) or not -99 <= v <= 99 for v in (left, right)):
        raise ValueError("Multiplication operands must be integers in -99..99")
    variants = {
        "standard": f"Calculate {left} times {right}. Reply with the decimal number only.",
        "paraphrase": f"What is the product of {left} and {right}? Return only the integer.",
        "italian": f"Quanto fa {left} per {right}? Rispondi solo con il numero intero.",
    }
    if variant not in variants:
        raise ValueError("variant must be standard, paraphrase or italian")
    if output_contract not in ("integer","number"):
        raise ValueError("output_contract must be integer or number")
    prompt = ("<|im_start|>system\nReply with the requested answer only.<|im_end|>\n<|im_start|>user\n"
              +variants[variant]+"<|im_end|>\n<|im_start|>assistant\n")
    result = {"id": uuid.uuid4().hex, "prompt": prompt, "expected": str(left*right), "split": split,
              "group": "multiply:"+":".join(map(str, sorted((left, right)))), "verifier": output_contract,
              "oracle": {"kind": "multiplication", "left": left, "right": right, "variant": variant}}
    if output_contract != "integer": result["oracle"]["output_contract"] = output_contract
    if completion is not None:
        if not isinstance(completion,str) or not 1 <= len(completion.encode()) <= 256 or not grade(result,completion):
            raise ValueError("Completion must satisfy the independent oracle and output contract")
        result["completion"] = completion
    return result


def _validate_case(case):
    if (not isinstance(case.get("id"), str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", case["id"]) or
            case.get("split") not in SPLITS or case.get("verifier") not in ("exact", "integer", "number") or
            not isinstance(case.get("prompt"), str) or not 1 <= len(case["prompt"].encode()) <= 8192 or
            not isinstance(case.get("expected"), str) or not 1 <= len(case["expected"].encode()) <= 256 or
            not isinstance(case.get("group"), str) or not 1 <= len(case["group"]) <= 128):
        raise ValueError("Invalid case, split, verifier or text bounds")
    oracle = case.get("oracle", {})
    if case["verifier"] == "integer" and not re.fullmatch(r"[+-]?[0-9]{1,12}", case["expected"]):
        raise ValueError("Integer labels must be bounded integers")
    if case["verifier"] == "number" and _number(case["expected"]) is None:
        raise ValueError("Number labels must be bounded finite decimal numbers")
    if oracle.get("kind") == "multiplication":
        actual = multiplication_case(oracle["left"], oracle["right"], case["split"], oracle["variant"],oracle.get("output_contract","integer"))
        if any(case.get(k) != actual[k] for k in ("prompt", "expected", "group", "verifier")):
            raise ValueError("Multiplication prompt/label does not match its independent oracle")
    elif oracle.get("kind") != "human" or not isinstance(oracle.get("verified_by"), str) or not oracle["verified_by"].strip():
        raise ValueError("Exact cases require explicit human label provenance")
    if "completion" in case:
        completion = case["completion"]
        if not isinstance(completion,str) or not 1 <= len(completion.encode()) <= 256 or not grade(case,completion):
            raise ValueError("Completion does not satisfy the frozen label and output contract")


def grade(case, text):
    text = text.strip()
    if case["verifier"] == "integer":
        return bool(re.fullmatch(r"[+-]?[0-9]{1,12}", text)) and int(text) == int(case["expected"])
    if case["verifier"] == "number":
        value = _number(text)
        return value is not None and value == _number(case["expected"])
    return text == case["expected"]


def answer_metrics(case, text):
    """Keep the frozen lexical grade distinct from number-only numeric value."""
    text = text.strip()
    primary = grade(case,text)
    if case["verifier"] not in ("integer","number"):
        return {"primary_correct":primary,"format_valid":None,"number_only":None,"numeric_only_correct":None}
    value = _number(text); number = value is not None; numeric = number and value == _number(case["expected"])
    return {"primary_correct":primary,"format_valid":number if case["verifier"] == "number" else bool(re.fullmatch(r"[+-]?[0-9]{1,12}",text)),
            "number_only":number,"numeric_only_correct":numeric}


def tokenize(native, model, text):
    if not isinstance(text, str) or len(text.encode()) > 65536:
        raise ValueError("Tokenizer text must be at most 64 KiB")
    with GGUF(model) as source: compact = source._meta_scalar("general.architecture") == "qwen2moe_path"
    command = [str(native), "--model", str(model), "--tokenize-only", "--prompt", text]
    if compact: command.append("--compact-path")
    result = subprocess.run(command,
                            capture_output=True, text=True, timeout=60, shell=False)
    if result.returncode:
        raise ValueError("Native tokenization failed: "+result.stderr[-2000:])
    value = json.loads(result.stdout)
    if len(value.get("token_ids", [])) > 4096:
        raise ValueError("Tokenization result exceeds 4096 tokens")
    return value


class Laboratory:
    def __init__(self, root, jobs: TraceJobs, allowed_roots, completed_log_handler=None,min_free_bytes=0):
        self.root = Path(root).resolve(); self.root.mkdir(parents=True, exist_ok=True)
        self.jobs = jobs
        self.allowed_roots = [Path(path).resolve() for path in allowed_roots]
        self.lock = threading.RLock()
        self.running = {}
        self.active_run = None
        self.completed_log_handler=completed_log_handler
        self.min_free_bytes=min_free_bytes

    def _native_sha256(self):
        native=shutil.which(self.jobs.native) if self.jobs.native else None
        if not native:return None
        digest=hashlib.sha256()
        with Path(native).open("rb") as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b""):digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _trials(entries,cases,config):
        trials=[(name,case,repeat) for name in entries for case in cases for repeat in range(config["repeats"])]
        if config.get("paired_order_seed") is not None:
            trials=[];rng=random.Random(config["paired_order_seed"])
            pairs=[(case,repeat) for case in cases for repeat in range(config["repeats"])];rng.shuffle(pairs)
            for case,repeat in pairs:
                names=list(entries);rng.shuffle(names);trials.extend((name,case,repeat) for name in names)
        return trials

    def _lab(self, lab_id):
        if not isinstance(lab_id, str) or not re.fullmatch(r"[a-f0-9]{32}", lab_id):
            raise ValueError("Invalid laboratory ID")
        path = (self.root/lab_id).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError("Laboratory outside configured work root")
        return path

    def _suite(self, lab_id, frozen=False):
        suite = json.loads((self._lab(lab_id)/"dataset.json").read_text())
        for case in suite["cases"]: _validate_case(case)
        if suite.get("frozen") and suite.get("dataset_sha256") != _digest(suite["cases"]):
            raise ValueError("Frozen dataset was altered")
        if frozen and not suite.get("frozen"):
            raise ValueError("Freeze the dataset before native experiments")
        return suite

    def _event(self, lab_id, kind, **fields):
        with (self._lab(lab_id)/"journal.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"time": _now(), "event": kind, **fields}, allow_nan=False)+"\n")
            file.flush(); os.fsync(file.fileno())

    def create(self, name):
        if not isinstance(name, str) or not 1 <= len(name) <= 128:
            raise ValueError("Name must be 1..128 characters")
        lab_id = uuid.uuid4().hex; path = self.root/lab_id; path.mkdir(); (path/"runs").mkdir()
        _atomic(path/"dataset.json", {"schema": 1, "name": name, "cases": [], "frozen": False})
        _atomic(path/"candidates.json", {})
        self._event(lab_id, "created", name=name)
        return {"lab_id": lab_id, "directory": str(path)}

    def add_case(self, lab_id, case):
        _validate_case(case)
        with self.lock:
            suite = self._suite(lab_id)
            if suite["frozen"]: raise ValueError("Frozen cases cannot be edited; create a new dataset version")
            if len(suite["cases"]) >= 64: raise ValueError("Dataset limit is 64 cases")
            if any(c["prompt"] == case["prompt"] for c in suite["cases"]): raise ValueError("Duplicate prompt")
            if any(c["id"] == case["id"] for c in suite["cases"]): raise ValueError("Duplicate case ID")
            suite["cases"].append(case); _atomic(self._lab(lab_id)/"dataset.json", suite)
            self._event(lab_id, "case_added", case_id=case["id"], split=case["split"], group=case["group"])
        return {"case_id": case["id"], "split": case["split"], "expected": case["expected"]}

    def freeze(self, lab_id):
        with self.lock:
            suite = self._suite(lab_id)
            if not suite["cases"]: raise ValueError("Dataset is empty")
            groups = {}
            for case in suite["cases"]: groups.setdefault(case["group"], set()).add(case["split"])
            if any("holdout" in roles and len(roles) > 1 for roles in groups.values()):
                raise ValueError("Holdout semantic groups overlap training/development, including reversed operands")
            suite.update(frozen=True, dataset_sha256=_digest(suite["cases"]))
            _atomic(self._lab(lab_id)/"dataset.json", suite)
            self._event(lab_id, "frozen", dataset_sha256=suite["dataset_sha256"])
            return self.info(lab_id)

    def info(self, lab_id, include_holdout=False):
        with self.lock:
            suite = self._suite(lab_id)
            return {"name": suite["name"], "frozen": suite["frozen"], "dataset_sha256": suite.get("dataset_sha256"),
                    "counts": dict(Counter(c["split"] for c in suite["cases"])),
                    "cases": [c for c in suite["cases"] if include_holdout or c["split"] != "holdout"],
                    "candidates": json.loads((self._lab(lab_id)/"candidates.json").read_text())}

    def _file(self, path):
        path = Path(path).expanduser().resolve(strict=True)
        if not any(path.is_relative_to(root) for root in self.allowed_roots) or not path.is_file() or path.suffix.lower() != ".gguf":
            raise ValueError("Candidate/adapter must be a GGUF inside configured model/work roots")
        return path

    def register(self, lab_id, name, model, adapters=()):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", name) or len(adapters) > 4:
            raise ValueError("Use a short candidate identifier and up to four adapters")
        source = self._file(model); paths = [self._file(p) for p in adapters]
        if len(set(paths)) != len(paths): raise ValueError("Duplicate adapters require an explicitly fitted new version")
        with GGUF(source) as base:
            if not base.validate()["complete"]:
                raise ValueError("Expected a complete GGUF candidate")
            compact = base._meta_scalar("general.architecture") == "qwen2moe_path"
            if compact and (base._meta_scalar("debugger.path.schema") != "1" or base._meta_scalar("debugger.path.runtime") != "compact"):
                raise ValueError("Invalid compact path model metadata")
            guard = compact or base._meta_scalar("debugger.path.runtime") == "guarded-v1"
            arch = base._meta_scalar("general.architecture")
            if compact: arch = "qwen2moe"
        for path in paths:
            with GGUF(path) as adapter:
                if not adapter.validate()["complete"] or adapter._meta_scalar("general.type") != "adapter" or adapter._meta_scalar("general.architecture") != arch:
                    raise ValueError("Invalid or incompatible adapter")
        files = [{"path": str(p), "size_bytes": p.stat().st_size, "stat": source_stat(p)} for p in [source, *paths]]
        for item in files[1:]:
            with Path(item["path"]).open("rb") as handle:
                digest = hashlib.sha256()
                for chunk in iter(lambda: handle.read(1024*1024), b""): digest.update(chunk)
                item["sha256"] = digest.hexdigest()
        entry = {"model": str(source), "adapters": [str(p) for p in paths], "files": files,
                 "require_path_guard": guard, "compact_path": compact, "fingerprint": _digest(files),
                 "inference_artifact_bytes": sum(item["size_bytes"] for item in files)}
        with self.lock:
            path = self._lab(lab_id)/"candidates.json"; entries = json.loads(path.read_text())
            if name in entries: raise ValueError("Candidate names are immutable; register a new version")
            entries[name] = entry; _atomic(path, entries)
            self._event(lab_id, "candidate_registered", candidate=name, fingerprint=entry["fingerprint"])
        return entry

    def _candidate(self, lab_id, name):
        entries = json.loads((self._lab(lab_id)/"candidates.json").read_text())
        if name not in entries: raise ValueError("Unknown candidate")
        entry = entries[name]
        for item in entry["files"]:
            path = self._file(item["path"])
            if path.stat().st_size != item["size_bytes"] or source_stat(path) != item["stat"]:
                raise ValueError("Candidate changed; register a new immutable version")
        return entry

    def status(self, lab_id, run_id):
        if not re.fullmatch(r"[a-f0-9]{32}", run_id): raise ValueError("Invalid run ID")
        with self.lock:
            return json.loads((self._lab(lab_id)/"runs"/(run_id+".json")).read_text())

    def start(self, lab_id, candidates, mode="evaluate", gpu_layers=0, repeats=1,
              include_holdout=False, ctx_size=128, n_predict=8, paired_order_seed=None, splits=None):
        if mode not in ("evaluate", "collect", "route") or not 1 <= len(candidates) <= 4 or len(set(candidates)) != len(candidates):
            raise ValueError("Use evaluate/collect/route and one to four distinct candidates")
        if mode == "route" and include_holdout:
            raise ValueError("Holdout routes must never be collected for extraction")
        if mode == "collect" and (len(candidates) != 1 or include_holdout):
            raise ValueError("Collection uses one base candidate and never reads holdout cases")
        if mode == "collect" and repeats != 1:
            raise ValueError("Collection records each fitting case once; repetitions belong to free-generation evaluation")
        if not 1 <= repeats <= 3 or not 0 <= gpu_layers <= 999 or not 16 <= ctx_size <= 4096 or not 1 <= n_predict <= 64:
            raise ValueError("Invalid experiment resource bounds")
        if paired_order_seed is not None and (type(paired_order_seed) is not int or not 0 <= paired_order_seed < 2**32):
            raise ValueError("paired_order_seed must be an integer in 0..2^32-1")
        if splits is not None and (not isinstance(splits, list) or not splits or len(set(splits)) != len(splits) or any(s not in SPLITS for s in splits)):
            raise ValueError("splits must be a nonempty list of distinct dataset split names")
        if mode == "collect" and splits is not None:
            raise ValueError("Collection always includes all edit/preserve cases")
        selected_splits = sorted(splits if splits is not None else ["edit", "preserve"] if mode == "collect" else SPLITS if include_holdout else SPLITS-{"holdout"})
        if ("holdout" in selected_splits) != include_holdout:
            raise ValueError("Holdout selection requires include_holdout and cannot be collected implicitly")
        with self.lock:
            if self.active_run is not None: raise ValueError("Another laboratory experiment is running")
            suite = self._suite(lab_id, frozen=True)
            entries = {name: self._candidate(lab_id, name) for name in candidates}
            if mode == "collect" and entries[candidates[0]]["adapters"]:
                raise ValueError("Collect fitting states from an unadapted base; evaluate adapters separately")
            cases = [c for c in suite["cases"] if c["split"] in selected_splits]
            if not cases: raise ValueError("No cases selected")
            if include_holdout:
                claim = sorted(entry["fingerprint"] for entry in entries.values())
                generation = {"ctx_size": ctx_size, "n_predict": n_predict, "threads": 4}
                path = self._lab(lab_id)/"holdout-claim.json"
                if path.exists():
                    old_claim = json.loads(path.read_text())
                    if old_claim["candidate_fingerprints"] != claim:
                        raise ValueError("Holdout already consumed by a different candidate set; use a fresh final test dataset")
                    if old_claim.get("evaluation_splits", sorted(SPLITS)) != selected_splits:
                        raise ValueError("Holdout split selection is frozen; use a fresh final dataset")
                    previous_generation = old_claim.get("generation_config")
                    if previous_generation is None:
                        # Upgrade early ledgers only when their recorded final runs agree.
                        recorded = {}
                        for old_run in (self._lab(lab_id)/"runs").glob("*.json"):
                            old = json.loads(old_run.read_text())
                            if old["config"].get("include_holdout") and sorted(c["fingerprint"] for c in old["candidates"].values()) == claim:
                                settings = {k: old["config"][k] for k in generation}
                                recorded[_digest(settings)] = settings
                        if len(recorded) != 1: raise ValueError("Ambiguous legacy holdout settings; use a fresh final dataset")
                        previous_generation = next(iter(recorded.values()))
                    if previous_generation != generation:
                        raise ValueError("Holdout generation settings are frozen; use a fresh final dataset")
                _atomic(path, {"candidate_fingerprints": claim, "dataset_sha256": suite["dataset_sha256"],
                               "generation_config": generation, "evaluation_splits": selected_splits})
            run_id = uuid.uuid4().hex
            state = {"run_id": run_id, "mode": mode, "state": "running", "started": _now(),
                     "native_sha256":self._native_sha256(),
                     "dataset_sha256": suite["dataset_sha256"], "candidates": entries,
                     "config": {"gpu_layers": gpu_layers, "ctx_size": ctx_size, "n_predict": 0 if mode == "collect" else n_predict,
                                "generation_mode": "teacher_forced" if mode == "collect" else "free_generation",
                                "threads": 4, "repeats": repeats, "include_holdout": include_holdout,
                                "paired_order_seed": paired_order_seed, "splits": selected_splits},
                     "total": len(cases)*len(candidates)*repeats, "completed": 0, "records": []}
            path = self._lab(lab_id)/"runs"/(run_id+".json"); _atomic(path, state)
            cancel = threading.Event()
            thread = threading.Thread(target=self._worker, args=(lab_id, path, state, cases, cancel), daemon=True)
            self.running[run_id] = (thread, cancel)
            self.active_run = run_id
            self._event(lab_id, "run_started", run_id=run_id, mode=mode, include_holdout=include_holdout)
            thread.start()
            return {"lab_id": lab_id, "run_id": run_id, "state": "running", "total": state["total"]}

    def resume(self,lab_id,run_id,expected_native_sha256=None):
        """Resume a terminal development evaluation, preserving every successful trial."""
        with self.lock:
            if self.active_run is not None or any(j["process"].poll() is None for j in self.jobs.jobs.values()):
                raise ValueError("Wait for or cancel the active native experiment before resuming")
            state=self.status(lab_id,run_id);config=state["config"]
            if state["state"] not in ("cancelled","failed") or state["mode"]!="evaluate" or config["include_holdout"]:
                raise ValueError("Resume only terminal cancelled/failed development evaluations; never repeat completed or holdout runs")
            native=self._native_sha256();expected=state.get("native_sha256") or expected_native_sha256
            if (not expected or not re.fullmatch(r"[a-f0-9]{64}",expected) or native!=expected
                    or (expected_native_sha256 is not None and native!=expected_native_sha256)):
                raise ValueError("Resume requires the unchanged native binary SHA256; supply its frozen digest for legacy runs")
            suite=self._suite(lab_id,frozen=True)
            if suite["dataset_sha256"]!=state["dataset_sha256"]:raise ValueError("Resume dataset changed")
            for name,old in state["candidates"].items():
                if self._candidate(lab_id,name)!=old:raise ValueError("Resume candidate changed")
            cases=[c for c in suite["cases"] if c["split"] in config["splits"]]
            trials=self._trials(state["candidates"],cases,config)
            previous=[(r["candidate"],r["case_id"],r["repeat"]) for r in state["records"]]
            prefix=[(n,c["id"],repeat) for n,c,repeat in trials[:len(previous)]]
            if (previous!=prefix or len(set(previous))!=len(previous) or len(previous)!=state["completed"]
                    or len(trials)!=state["total"] or len(previous)>=len(trials)):
                raise ValueError("Completed resume trials do not form the frozen paired-order prefix")
            by_id={c["id"]:c for c in cases}
            for row in state["records"]:
                trace=Path(row["trace"]).resolve(strict=True)
                if not trace.is_relative_to(self.jobs.work):raise ValueError("Completed resume trace escaped work root")
                events=list(iter_events(trace));header=events[0];summary=next((e for e in events if e["event"]=="summary"),{})
                tokens=[e for e in events if e["event"]=="token" and not e.get("is_eog")]
                text=bytes(b for e in tokens for b in e.get("piece_bytes",e.get("piece","").encode())).decode("utf-8",errors="replace")
                entry=state["candidates"][row["candidate"]]
                if (row["returncode"]!=0 or row["result"] not in ("correct","incorrect") or summary.get("status")!="completed"
                        or text!=row["text"] or summary.get("stop_reason")!=row["stop_reason"]
                        or (row["result"]=="correct")!=grade(by_id[row["case_id"]],text)
                        or header["tracing_enabled"] or header["interactive"] or header["replay_token_ids"]
                        or header["sampling"]!="greedy_argmax" or header["ctx_size"]!=((config["ctx_size"]+255)//256)*256
                        or header["source_file"]!=entry["model"] or [a["path"] for a in header["adapter_files"]]!=entry["adapters"]
                        or any(source_stat(Path(f["path"]))!=f["stat"] for f in header["source_files"]+header["adapter_files"])
                        or header["gpu_layers_requested"]!=config["gpu_layers"] or header["n_predict"]!=config["n_predict"]
                        or header["threads"]!=config["threads"]):
                    raise ValueError("A completed native resume record failed validation; no trial is silently repeated")
                if self.completed_log_handler:self.completed_log_handler({"trace_path":str(trace)})
            path=self._lab(lab_id)/"runs"/(run_id+".json")
            snapshot=path.with_name(run_id+".before-resume-"+str(len(state.get("resumptions",[]))+1)+".json")
            if snapshot.exists():raise ValueError("Resume snapshot already exists")
            _atomic(snapshot,state)
            state.setdefault("resumptions",[]).append({"at":_now(),"previous_state":state["state"],
                "previous_completed":state["completed"],"previous_error":state.get("error"),"native_sha256":native,
                "preserved_trial_job_ids":[r["job_id"] for r in state["records"]]})
            state.update(state="running",native_sha256=native);state.pop("error",None);state.pop("ended",None);_atomic(path,state)
            cancel=threading.Event();thread=threading.Thread(target=self._worker,args=(lab_id,path,state,cases,cancel),daemon=True)
            self.running[run_id]=(thread,cancel);self.active_run=run_id
            self._event(lab_id,"run_resumed",run_id=run_id,completed=state["completed"],remaining=state["total"]-state["completed"])
            thread.start()
            return {"lab_id":lab_id,"run_id":run_id,"state":"running","completed":state["completed"],
                    "total":state["total"],"remaining":state["total"]-state["completed"]}

    def _wait_job(self, job_id, cancel):
        while True:
            status = self.jobs.status(job_id)
            if status["state"] not in ("running", "paused"): return status
            if cancel.wait(.02):
                self.jobs.cancel(job_id)
                raise InterruptedError("Laboratory experiment cancelled")

    def _worker(self, lab_id, path, state, cases, cancel):
        try:
            config = state["config"]
            entries = state["candidates"]
            completed={(r["candidate"],r["case_id"],r["repeat"]) for r in state["records"]}
            trials=[(n,c,repeat) for n,c,repeat in self._trials(entries,cases,config) if (n,c["id"],repeat) not in completed]
            for name, case, repeat in trials:
                entry = entries[name]
                if cancel.is_set(): raise InterruptedError("Laboratory experiment cancelled")
                if self.min_free_bytes and shutil.disk_usage(self.jobs.work).free<self.min_free_bytes:
                    raise OSError("Insufficient free space before the next native trial; completed records preserved")
                self._candidate(lab_id, name)
                collect = state["mode"] == "collect"
                routing = state["mode"] == "route"
                job = self.jobs.start(entry["model"], case["prompt"], timeout_seconds=180,
                    n_predict=0 if collect else config["n_predict"], ctx_size=config["ctx_size"],
                    gpu_layers=config["gpu_layers"], threads=4, adapters=entry["adapters"],
                    require_path_guard=entry["require_path_guard"], compact_path=entry.get("compact_path", False), save_logits=collect,
                    replay_text=case.get("completion",case["expected"]) if collect else None,
                    filters=["result_norm", "ffn_moe_topk"] if collect else ["ffn_moe_topk"] if routing else ["l_out"],
                    max_events=4096, max_tensor_bytes=65536 if collect or routing else 0,
                    max_total_bytes=4194304 if collect or routing else 0, save_tensor_data=collect or routing, no_trace=not (collect or routing))
                status = self._wait_job(job["job_id"], cancel)
                log_storage=self.completed_log_handler(status) if self.completed_log_handler else None
                trace = Path(status["trace_path"])
                events = list(iter_events(trace)) if trace.exists() else []
                tokens = [e for e in events if e.get("event") == "token" and not e.get("is_eog")]
                raw = bytes(b for e in tokens for b in e.get("piece_bytes", e.get("piece", "").encode()))
                text = raw.decode("utf-8", errors="replace")
                error = next((e["message"] for e in events if e.get("event") == "error"), None)
                ok = status["state"] == "completed" and status["returncode"] == 0
                result = "collected" if ok and collect else "correct" if ok and grade(case, text) else "incorrect" if ok else "coverage_miss" if error and "path coverage missing" in error else "runtime_error"
                record = {"case_id": case["id"], "split": case["split"], "candidate": name, "repeat": repeat,
                          "result": result, "text": text, "expected": case["expected"], "error": error,
                          "verification":answer_metrics(case,text) if ok and not collect else None,
                          "completion":case.get("completion",case["expected"]) if collect else None,
                          "job_id": job["job_id"], "trace": str(trace), "returncode": status["returncode"]}
                summary = next((e for e in events if e.get("event") == "summary"), {})
                record["stop_reason"] = summary.get("stop_reason")
                if log_storage:record["log_storage"]=log_storage
                if not ok and not error: record["error"] = status.get("log_tail", "")[-2000:]
                measure = next((e for e in events if e.get("event") == "measurement"), None)
                if measure:
                    record["metrics"] = {"inference_seconds": measure["evaluation"]["prefill_seconds"]+measure["evaluation"]["decode_seconds"],
                                         "load_seconds": measure["model_load_seconds"], "peak_rss_bytes": measure["process_peak_rss_bytes"],
                                         "adapter_load_seconds": measure.get("adapter_load_seconds", 0),
                                         "prefill_seconds": measure["evaluation"]["prefill_seconds"],
                                         "decode_seconds": measure["evaluation"]["decode_seconds"],
                                         "prefill_tokens": measure["evaluation"]["prefill_tokens"],
                                         "decode_tokens": measure["evaluation"]["decode_tokens"],
                                         "runtime_buffers": measure.get("runtime_buffers"),
                                         "tracing": measure["evaluation"]["tracing"]}
                if collect and ok: record["diagnosis"] = completion_diagnosis(trace)
                with self.lock:
                    state["records"].append(record); state["completed"] += 1; _atomic(path, state)
                    self._event(lab_id, "case_completed", run_id=state["run_id"], candidate=name, case_id=case["id"], result=result)
            state["state"] = "completed"
        except InterruptedError as error:
            state.update(state="cancelled", error=str(error))
        except Exception as error:
            state.update(state="failed", error=str(error))
        finally:
            with self.lock:
                try:
                    state["ended"] = _now(); _atomic(path, state)
                    self._event(lab_id, "run_finished", run_id=state["run_id"], state=state["state"])
                finally:
                    self.active_run = None

    def fit(self, lab_id, collection_id, margin=2.0, ridge=1e-6, edit_policy="margin"):
        with self.lock:
            suite = self._suite(lab_id, frozen=True); run = self.status(lab_id, collection_id)
            if run["mode"] != "collect" or run["state"] != "completed" or run["dataset_sha256"] != suite["dataset_sha256"]:
                raise ValueError("Use a completed collection from this frozen dataset")
            allowed = {c["id"]: c["split"] for c in suite["cases"] if c["split"] in ("edit", "preserve")}
            if any(r["case_id"] not in allowed or r["split"] != allowed[r["case_id"]] or r["result"] != "collected" for r in run["records"]):
                raise ValueError("Fitting accepts complete edit/preservation records only")
            cases = {c["id"]:c for c in suite["cases"]}
            if any(r.get("completion",cases[r["case_id"]]["expected"]) != cases[r["case_id"]].get("completion",cases[r["case_id"]]["expected"]) for r in run["records"]):
                raise ValueError("Recorded completion differs from frozen fitting target")
            candidate = next(iter(run["candidates"]))
            baseline_runs = []
            for file in (self._lab(lab_id)/"runs").glob("*.json"):
                previous = json.loads(file.read_text())
                if (previous["mode"] == "evaluate" and previous["state"] == "completed" and previous["dataset_sha256"] == suite["dataset_sha256"]
                        and candidate in previous["candidates"]
                        and previous["config"]["gpu_layers"] == run["config"]["gpu_layers"]
                        and previous["config"]["ctx_size"] == run["config"]["ctx_size"]):
                    baseline_runs.append(previous)
            latest = max(baseline_runs, key=lambda r: r["started"]) if baseline_runs else {"records": []}
            baseline_records = [r for r in latest["records"] if r["candidate"] == candidate]
            for case_id, split in allowed.items():
                if split == "preserve":
                    results = [r for r in baseline_records if r["case_id"] == case_id]
                    if not results or any(r["result"] != "correct" for r in results):
                        raise ValueError("Preservation cases must first pass independent baseline evaluation on this backend")
            output = self._lab(lab_id)/("readout-"+uuid.uuid4().hex+".gguf")
            result = fit_readout_edit([r["trace"] for r in run["records"] if r["split"] == "edit"],
                                      [r["trace"] for r in run["records"] if r["split"] == "preserve"], output, margin, ridge, edit_policy)
            result.update(dataset_sha256=suite["dataset_sha256"], collection_id=collection_id)
            _atomic(output.with_suffix(".json"), result)
            self._event(lab_id, "experimental_edit_fitted", output=result.get("output"), status=result["status"])
            return result

    def compare(self, lab_id, run_id, reference, candidate):
        suite = self._suite(lab_id, frozen=True); run = self.status(lab_id, run_id)
        cases = {case["id"]:case for case in suite["cases"]}
        if run["mode"] != "evaluate" or run["state"] != "completed" or any(c not in run["candidates"] for c in (reference, candidate)):
            raise ValueError("Use a completed joint evaluation containing both candidates")
        grouped = {}
        for record in run["records"]:
            grouped.setdefault((record["case_id"], record["repeat"]), {})[record["candidate"]] = record
        regressions, corrections, metrics, paired = [], [], {}, []
        for values in grouped.values():
            a, b = values[reference], values[candidate]
            if a["result"] == "correct" and b["result"] != "correct": regressions.append({"case_id": a["case_id"], "split": a["split"], "result": b["result"]})
            if a["result"] != "correct" and b["result"] == "correct": corrections.append({"case_id": a["case_id"], "split": a["split"]})
            if a["result"] == b["result"] == "correct" and "metrics" in a and "metrics" in b:
                paired.append({"case_id": a["case_id"], "repeat": a["repeat"],
                               "reference_seconds": a["metrics"]["inference_seconds"],
                               "candidate_seconds": b["metrics"]["inference_seconds"]})
        for name in (reference, candidate):
            records = [r for r in run["records"] if r["candidate"] == name]
            successful = [r["metrics"] for r in records if "metrics" in r]
            verified = [answer_metrics(cases[r["case_id"]],r["text"]) for r in records if r["result"] in ("correct","incorrect")]
            metrics[name] = {"results": dict(Counter(r["result"] for r in records)),
                             "secondary_numeric_only_correct":sum(v["numeric_only_correct"] is True for v in verified),
                             "secondary_numeric_evaluated":sum(v["numeric_only_correct"] is not None for v in verified),
                             "secondary_scope":"number-only exact Decimal value; frozen primary lexical grade is unchanged",
                             "by_split": {s: dict(Counter(r["result"] for r in records if r["split"] == s)) for s in SPLITS},
                             "artifact_bytes": run["candidates"][name]["inference_artifact_bytes"],
                             "median_inference_seconds": statistics.median(r["inference_seconds"] for r in successful) if successful else None,
                             "median_peak_rss_bytes": statistics.median(r["peak_rss_bytes"] for r in successful if r["peak_rss_bytes"] is not None) if any(r["peak_rss_bytes"] is not None for r in successful) else None}
        result = {"reference": reference, "candidate": candidate, "dataset_sha256": run["dataset_sha256"],
                  "regressions": regressions, "corrections": corrections, "metrics": metrics,
                  "preservation_regressions": sum(r["split"] == "preserve" for r in regressions),
                  "heldout_evaluated": run["config"]["include_holdout"],
                  "matched_correct_timing_pairs": paired, "repeats": run["config"]["repeats"],
                  "timing_scope": "descriptive sequential native runs; load time separate; no tracing; repeat counts and workload mix must be considered",
                  "automatic_promotion": False}
        _atomic(self._lab(lab_id)/("comparison-"+run_id+".json"), result)
        return result

    def cancel(self, run_id):
        with self.lock:
            if run_id not in self.running: raise ValueError("No active laboratory run with that ID")
            self.running[run_id][1].set()
        return {"run_id": run_id, "cancel_requested": True}

    def causal_start(self, lab_id, candidate, case_id, block, factors, slots, gpu_layers=0, ctx_size=128):
        if (isinstance(block, bool) or not isinstance(block, int) or not 0 <= block < 256 or
                not factors or not slots or len(factors)*len(slots) > 15 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not -2 <= v <= 2 for v in factors) or
                any(v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0) for v in slots) or
                not 0 <= gpu_layers <= 999 or not 16 <= ctx_size <= 4096):
            raise ValueError("Use a valid block and <=15 combinations with finite factors -2..2")
        with self.lock:
            if self.active_run is not None: raise ValueError("Another laboratory experiment is running")
            suite = self._suite(lab_id, frozen=True); entry = self._candidate(lab_id, candidate)
            case = next((c for c in suite["cases"] if c["id"] == case_id), None)
            if not case or case["split"] == "holdout": raise ValueError("Causal search cannot inspect holdout cases")
            with GGUF(entry["model"]) as model:
                if (model._meta_scalar("general.architecture") != "qwen2moe" or
                        block >= model._meta_scalar("qwen2moe.block_count") or
                        any(slot is not None and slot >= model._meta_scalar("qwen2moe.expert_used_count") for slot in slots)):
                    raise ValueError("Unsupported Qwen2MoE intervention block or slot")
            trials = [(1.0, None)] + list(dict.fromkeys((float(f), s) for f in factors for s in slots if f != 1 or s is not None))
            run_id = uuid.uuid4().hex
            state = {"run_id": run_id, "mode": "causal", "state": "running", "started": _now(),
                     "dataset_sha256": suite["dataset_sha256"], "candidates": {candidate: entry},
                     "config": {"gpu_layers": gpu_layers, "ctx_size": ctx_size, "block": block},
                     "total": len(trials), "completed": 0, "records": [],
                     "scope": "fresh contexts; scale slot across all submitted prefill rows; expert IDs can vary by row; first target token only; activation edits are not persistent model edits"}
            path = self._lab(lab_id)/"runs"/(run_id+".json"); _atomic(path, state)
            cancel = threading.Event()
            thread = threading.Thread(target=self._causal_worker, args=(lab_id, path, state, case, trials, cancel), daemon=True)
            self.running[run_id] = (thread, cancel)
            self.active_run = run_id
            self._event(lab_id, "causal_started", run_id=run_id, case_id=case_id, block=block)
            thread.start()
            return {"lab_id": lab_id, "run_id": run_id, "state": "running", "total": len(trials)}

    def causal_decode_start(self,lab_id,candidate,case_id,blocks,steps,factors,slots=(None,),
                            component="moe_gate",gpu_layers=0,ctx_size=128,n_predict=8,expert_groups=None,
                            channel_groups=None,all_prediction_steps=False,capture_bytes=16*1024*1024):
        from .causal_sequence import start_causal_sequence
        return start_causal_sequence(self,lab_id,candidate,case_id,blocks,steps,factors,slots,
                                     component,gpu_layers,ctx_size,n_predict,expert_groups,channel_groups,all_prediction_steps,capture_bytes)

    def _pause(self, job_id, previous_pause, cancel):
        while True:
            status = self.jobs.status(job_id)
            if status["state"] not in ("running", "paused"): return status
            if status["state"] == "paused" and status["debug"]["pause_id"] > previous_pause: return status
            if cancel.wait(.02):
                self.jobs.cancel(job_id); raise InterruptedError("Laboratory experiment cancelled")

    def _causal_worker(self, lab_id, path, state, case, trials, cancel):
        try:
            name, entry = next(iter(state["candidates"].items()))
            first = tokenize(self.jobs.native, entry["model"], case["expected"])["token_ids"][0]
            baseline = None
            for factor, slot in trials:
                if cancel.is_set(): raise InterruptedError("Laboratory experiment cancelled")
                self._candidate(lab_id, name)
                record = {"case_id": case["id"], "block": state["config"]["block"], "factor": factor, "slot": slot}
                job = None
                try:
                    node = "ffn_moe_gate-"+str(state["config"]["block"])
                    job = self.jobs.start(entry["model"], case["prompt"], timeout_seconds=180,
                        interactive=True, breakpoints=[node], save_logits=True, n_predict=0,
                        ctx_size=state["config"]["ctx_size"], gpu_layers=state["config"]["gpu_layers"], threads=4,
                        adapters=entry["adapters"], require_path_guard=entry["require_path_guard"], compact_path=entry.get("compact_path", False), filters=[node, "ffn_moe_topk"],
                        max_events=256, max_tensor_bytes=16*1024*1024, max_total_bytes=64*1024*1024, save_tensor_data=True)
                    record.update(job_id=job["job_id"], trace=job["trace_path"])
                    paused = self._pause(job["job_id"], -1, cancel)
                    if paused["state"] != "paused" or paused["debug"]["pause_kind"] != "node":
                        raise ValueError("Intervention breakpoint was not reached")
                    self.jobs.node_command(job["job_id"], paused["debug"]["pause_id"], factor=factor, expert_slot=slot)
                    edited = self._pause(job["job_id"], paused["debug"]["pause_id"], cancel)
                    if edited["state"] != "paused" or edited["debug"].get("edit_error"):
                        raise ValueError("Intervention rejected: "+str(edited.get("debug", {}).get("edit_error")))
                    self.jobs.node_command(job["job_id"], edited["debug"]["pause_id"], until_token=True)
                    finished = self._wait_job(job["job_id"], cancel)
                    if finished["state"] != "completed": raise ValueError(finished.get("log_tail", "")[-2000:])
                    _, run, rows, sidecar, _ = _read_index(record["trace"])
                    with sidecar.open("rb") as handle: values = _read_row(handle, rows[0]["vocab_size"], run["tensor_data_byte_order"])
                    if not all(math.isfinite(value) for value in values): raise ValueError("Nonfinite trial logits")
                    best = max(range(len(values)), key=values.__getitem__)
                    margin = values[first] - max(value for i, value in enumerate(values) if i != first)
                    if factor == 1 and slot is None: baseline = margin
                    record.update(result="measured", target_token_id=first, argmax_token_id=best,
                                  target_margin=margin, margin_delta=margin-baseline if baseline is not None else None, first_token_correct=best == first)
                except InterruptedError:
                    raise
                except Exception as error:
                    record.update(result="failed", error=str(error))
                finally:
                    if job and self.jobs.status(job["job_id"])["state"] in ("running", "paused"): self.jobs.cancel(job["job_id"])
                with self.lock:
                    state["records"].append(record); state["completed"] += 1; _atomic(path, state)
                    self._event(lab_id, "causal_trial", run_id=state["run_id"], result=record["result"], factor=factor, slot=slot)
            state["state"] = "completed"
        except InterruptedError as error:
            state.update(state="cancelled", error=str(error))
        except Exception as error:
            state.update(state="failed", error=str(error))
        finally:
            with self.lock:
                try:
                    state["ended"] = _now(); _atomic(path, state)
                    self._event(lab_id, "run_finished", run_id=state["run_id"], state=state["state"])
                finally:
                    self.active_run = None

    def close(self):
        entries = list(self.running.values())
        for thread, cancel in entries: cancel.set()
        for thread, _ in entries: thread.join(timeout=5)
