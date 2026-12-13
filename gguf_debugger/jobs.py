"""Run one bounded native trace at a time, without shell interpolation."""
from __future__ import annotations

import os
import copy
import json
import math
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

MAX_COMMAND_RECEIPTS = 128


def native_command(native: str, model: str | Path, prompt: str, output: str | Path,
                   n_predict: int = 8, ctx_size: int = 512, gpu_layers: int = 0,
                   threads: int = 4, filters: list[str] | None = None,
                   max_events: int = 256, max_tensor_bytes: int = 65536,
                   samples: int = 8, save_tensor_data: bool = False,
                   max_total_bytes: int = 16777216, require_path_guard: bool = False,
                   adapters: list[str] | None = None, replay_text: str | None = None,
                   no_trace: bool = False, compact_path: bool = False, audit_routing: bool = False,
                   replay_token_ids: list[int] | None = None,
                   defer_routing_capture: bool = False,
                   route_guard_mode: str = "immediate") -> list[str]:
    if type(defer_routing_capture) is not bool:raise ValueError("defer_routing_capture must be boolean")
    if route_guard_mode not in ("immediate", "post_router", "post_router_live"):
        raise ValueError("route_guard_mode must be immediate, post_router or post_router_live")
    if route_guard_mode in ("post_router", "post_router_live") and (defer_routing_capture or adapters):
        raise ValueError("Post-router modes require execution without adapters or deferred capture")
    executable = shutil.which(native) if not Path(native).is_absolute() else native
    if route_guard_mode == "post_router" and executable:
        executable = str(Path(executable).with_name("gguf-trace-postrouter"))
    if route_guard_mode == "post_router_live":
        from .live_guard import filters as live_filters
        filters = live_filters(filters)
        if not no_trace and not (audit_routing or require_path_guard or compact_path):
            raise ValueError("Live guard observation requires an active original-ID guard")
        if executable: executable = str(Path(executable).with_name("gguf-trace-postrouter-live"))
    if defer_routing_capture:
        if require_path_guard or compact_path or audit_routing or adapters:
            raise ValueError("Deferred routing requires passive original-layout execution without guards or adapters")
        if executable:executable=str(Path(executable).with_name("gguf-trace-deferred"))
    if not executable or not Path(executable).is_file() or not os.access(executable, os.X_OK):
        raise ValueError("Native tracer not found. Build gguf-trace and supply --native /absolute/path/to/gguf-trace.")
    if not 0 <= n_predict <= 4096 or not 16 <= ctx_size <= 131072 or n_predict >= ctx_size:
        raise ValueError("Invalid token/context limits")
    if not 0 <= gpu_layers <= 999 or not 1 <= threads <= 256:
        raise ValueError("gpu_layers must be 0..999 and threads 1..256")
    if not 1 <= max_events <= 100000 or not 0 <= max_tensor_bytes <= 16 * 1024 * 1024:
        raise ValueError("Invalid capture limits (max_events <= 100000, max_tensor_bytes <= 16 MiB)")
    if not 0 <= samples <= 1024 or len(prompt.encode("utf-8")) > 1024 * 1024:
        raise ValueError("samples must be 0..1024 and prompt <= 1 MiB")
    if not 0 <= max_total_bytes <= 1024 * 1024 * 1024:
        raise ValueError("max_total_bytes must be 0..1 GiB")
    selected = ["l_out"] if filters is None else filters
    if not selected or len(selected) > 32 or any(not value or len(value) > 128 for value in selected):
        raise ValueError("Supply 1..32 nonempty substring filters, each <= 128 characters")
    command = [str(Path(executable).resolve()), "--model", str(Path(model).resolve()),
               "--prompt", prompt, "--output", str(Path(output).resolve()),
               "--n-predict", str(n_predict), "--ctx-size", str(ctx_size),
               "--gpu-layers", str(gpu_layers), "--threads", str(threads),
               "--max-events", str(max_events), "--max-tensor-bytes", str(max_tensor_bytes),
               "--samples", str(samples), "--max-total-bytes", str(max_total_bytes)]
    if save_tensor_data:
        command.append("--save-tensor-data")
    if require_path_guard:
        command.append("--require-path-guard")
    if compact_path:
        command.extend(["--compact-path", "--no-replay-compare"])
    if audit_routing:
        if compact_path: raise ValueError("Compact paths already audit routes; use an original model for the control")
        command.extend(["--audit-routing", "--no-replay-compare"])
    if adapters:
        if len(adapters) > 4:
            raise ValueError("Supply at most four adapters")
        resolved = []
        from .reader import GGUF
        from .gate_activation import validate_gate_key_binding
        for adapter in adapters:
            path = Path(adapter).expanduser().resolve(strict=True)
            if not path.is_file() or path.suffix.lower() != ".gguf":
                raise ValueError("Adapters must be GGUF files")
            with GGUF(path) as header:
                kind = header._meta_scalar("adapter.type")
            resolved.append((path, kind))
        if any(kind == "gate_key" for _, kind in resolved):
            if len(resolved) != 1 or compact_path:
                raise ValueError("A gate-key branch requires one full original base and no other adapters")
            validate_gate_key_binding(model, resolved[0][0])
        for path, kind in resolved:
            command.extend(["--gate-key" if kind == "gate_key" else "--lora", str(path)])
    if replay_token_ids is not None:
        if (not isinstance(replay_token_ids, (list, tuple)) or not 1 <= len(replay_token_ids) <= 64
                or any(type(token) is not int or not 0 <= token <= 2147483647 for token in replay_token_ids)
                or replay_text is not None or n_predict != 0):
            raise ValueError("Use 1..64 explicit replay token IDs, n_predict=0 and no replay_text")
        for token in replay_token_ids:
            command.extend(["--replay-token", str(token)])
        command.append("--no-replay-compare")
    if replay_text is not None:
        if not isinstance(replay_text, str) or not replay_text or len(replay_text.encode()) > 65536 or n_predict != 0:
            raise ValueError("Replay text must be nonempty, <=64 KiB and use n_predict=0")
        command.extend(["--replay-text", replay_text, "--no-replay-compare"])
    if no_trace:
        if save_tensor_data:
            raise ValueError("no_trace conflicts with tensor persistence")
        command.append("--no-trace")
    if defer_routing_capture:command.append("--defer-routes")
    if route_guard_mode in ("post_router", "post_router_live"):
        command.extend(["--route-guard-mode", route_guard_mode, "--no-replay-compare"])
    for value in selected:
        command.extend(["--filter", value])
    return command


class TraceJobs:
    def __init__(self, native: str | None, work: str | Path):
        self.native = native
        self.work = Path(work).expanduser().resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.saved: dict[str, Path] = {}
        self.lock = threading.RLock()

    def start(self, model: str | Path, prompt: str, timeout_seconds: int = 120,
              interactive: bool = False, breakpoints: list[str] | None = None,
              save_logits: bool = False, stop_at_eog: bool = False, **options: Any) -> dict[str, Any]:
        if not self.native:
            raise ValueError("This server has no native tracer configured; start it with --native.")
        if not 1 <= timeout_seconds <= 3600:
            raise ValueError("timeout_seconds must be 1..3600")
        if stop_at_eog and not interactive: raise ValueError("stop_at_eog requires interactive execution")
        if options.get("defer_routing_capture") and (interactive or breakpoints):
            raise ValueError("Deferred routing supports passive tracing,without interactive breakpoints")
        if options.get("route_guard_mode") == "post_router" and (interactive or breakpoints):
            raise ValueError("Post-router mode supports passive execution without interactive breakpoints")
        if options.get("route_guard_mode") == "post_router_live" and interactive:
            from .live_guard import breakpoints as live_breakpoints
            breakpoints = live_breakpoints(breakpoints)
            if options.get("no_trace"):
                raise ValueError("Live guard interactive inspection requires tracing")
        if breakpoints is not None and (not interactive or len(breakpoints) > 32 or
                any(not isinstance(name, str) or not name or len(name) > 128 for name in breakpoints)):
            raise ValueError("Supply up to 32 nonempty breakpoint substrings of up to 128 characters for interactive jobs")
        with self.lock:
            if any(job["process"].poll() is None for job in self.jobs.values()):
                raise ValueError("Another trace is running. Check or cancel it before starting the next model execution.")
            if len(self.jobs) >= 1000:
                raise ValueError("This session reached 1000 jobs; restart the MCP server. Files remain on disk.")
            job_id = uuid.uuid4().hex
            trace = self.work / f"{job_id}.jsonl"
            log = self.work / f"{job_id}.log"
            command = native_command(self.native, model, prompt, trace, **options)
            if interactive:
                command.append("--interactive")
            if stop_at_eog:
                command.append("--stop-at-eog")
            for name in breakpoints or []:
                command.extend(["--breakpoint", name])
            if save_logits:
                command.append("--save-logits")
            with log.open("xb") as output:
                process = subprocess.Popen(command, stdin=subprocess.PIPE if interactive else subprocess.DEVNULL,
                                           stdout=subprocess.PIPE if interactive else output,
                                           stderr=output, shell=False)
            job = {"process": process, "trace": trace, "log": log,
                   "started": time.monotonic(), "timeout_seconds": timeout_seconds,
                   "stop_reason": None, "interactive": interactive, "ready": None,
                   "last_command_step": -1, "last_command_pause": -1}
            self.jobs[job_id] = job
            if interactive:
                threading.Thread(target=self._control_reader, args=(job_id,), daemon=True).start()
            watcher = threading.Thread(target=self._wait, args=(job_id,), daemon=True)
            watcher.start()
            return self.status(job_id)

    def _control_reader(self, job_id: str) -> None:
        job = self.jobs[job_id]
        stream = job["process"].stdout
        try:
            while True:
                line = stream.readline(65537)
                if not line:
                    return
                if len(line) > 65536:
                    self.cancel(job_id, reason="control_protocol_error")
                    return
                event = json.loads(line)
                if event.get("event") == "debug_ready":
                    with self.lock:
                        job["ready"] = event
        except (ValueError, OSError):
            self.cancel(job_id, reason="control_protocol_error")
        finally:
            stream.close()

    @staticmethod
    def _signature(request: dict[str, Any]) -> str:
        return json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @staticmethod
    def _available_pause(job: dict[str, Any], kind: str) -> bool:
        ready = job["ready"]
        return bool(job["interactive"] and job["process"].poll() is None and ready
                    and ready.get("pause_kind") == kind and ready["pause_id"] > job["last_command_pause"]
                    and ready.get("can_resume" if kind == "node" else "can_step"))

    @staticmethod
    def _retry_command(job: dict[str, Any], pause: int, signature: str) -> bool:
        previous = job.get("command_receipts", {}).get(pause)
        if previous is not None:
            if previous["signature"] != signature:
                raise ValueError(f"Pause {pause} already consumed by {previous['kind']}; a different command is not a retry")
            if previous["delivery"] != "submitted":
                raise ValueError("Previous command delivery failed; inspect or cancel the job instead of resending")
            return True
        if pause <= job["last_command_pause"]:
            raise ValueError(f"Pause {pause} already consumed; its retry receipt has expired")
        return False

    @staticmethod
    def _send_command(job: dict[str, Any], pause: int, kind: str, signature: str, command: str) -> None:
        # Reserve the pause before I/O: a failed flush can leave delivery unknown.
        # Retrying must never send that command for a second time.
        receipts = job.setdefault("command_receipts", {})
        receipt = {"pause_id": pause, "kind": kind, "signature": signature, "delivery": "failed"}
        receipts[pause] = receipt
        job["last_command_pause"] = pause
        if len(receipts) > MAX_COMMAND_RECEIPTS:
            receipts.pop(next(iter(receipts)))
        try:
            job["process"].stdin.write(command.encode())
            job["process"].stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise ValueError("Debug command delivery failed; the native command input may be closed") from error
        receipt["delivery"] = "submitted"

    def _command_status(self, job_id: str, pause: int, retry: bool) -> dict[str, Any]:
        job = self._job(job_id)
        receipt = job["command_receipts"][pause]
        result = self.status(job_id)
        result["command_receipt"] = {k: receipt[k] for k in ("pause_id", "kind", "delivery")}
        result["command_receipt"]["retry"] = retry
        # A receipt confirms submission, not that a native edit was applied.
        # edit_result/edit_error at the next pause provide that outcome.
        return result

    def _weight_snapshot(self, job: dict[str, Any], saved: dict[str, Any], cache_hit: bool) -> dict[str, Any]:
        result = copy.deepcopy(saved["result"])
        ready = job["ready"]
        current = self._available_pause(job, "node") and all(
            ready.get(key) == value for key, value in saved["identity"].items())
        cursor = ready["pause_id"] if current else None
        result.update(cache_hit=cache_hit, snapshot_is_current=bool(current),
                      current_pause_id=cursor, pause_id=cursor)
        return result

    def step(self, job_id: str, expected_step: int, token_id: int | None = None, *, _owner=None) -> dict[str, Any]:
        """Submit a token once. Only an identical retained request is a retry."""
        if not isinstance(expected_step, int) or isinstance(expected_step, bool) or expected_step < 0:
            raise ValueError("expected_step must be a nonnegative integer")
        if token_id is not None and (not isinstance(token_id, int) or isinstance(token_id, bool)
                                     or not 0 <= token_id <= 2147483647):
            raise ValueError("token_id must be a nonnegative integer")
        with self.lock:
            job = self._job(job_id)
            if job.get("_continuation_owner") is not None and job["_continuation_owner"] is not _owner:
                raise ValueError("This managed continuation owns its token commands; use job_cancel to stop it")
            signature = self._signature({"kind": "step", "token_id": token_id})
            steps = job.setdefault("step_receipts", {})
            if expected_step in steps:
                pause = steps[expected_step]
                if self._retry_command(job, pause, signature):
                    return self._command_status(job_id, pause, True)
            if job["last_command_step"] >= expected_step:
                raise ValueError("Token step already consumed and its retry receipt has expired")
            ready = job["ready"]
            if job.get("pending_weight_view"):
                raise ValueError("A weight inspection is pending; collect its reply before advancing")
            if not self._available_pause(job, "token") or ready["step"] != expected_step:
                raise ValueError("Wait for job_status to report paused and use its current step")
            if token_id is not None:
                # The vocabulary size is written in the first run record.
                with job["trace"].open("rb") as source:
                    run = json.loads(source.readline(2 * 1024 * 1024))
                if token_id >= run["tokenizer"]["vocab_size"]:
                    raise ValueError("token_id is outside the model vocabulary")
            pause = ready["pause_id"]
            steps[expected_step] = pause
            if len(steps) > MAX_COMMAND_RECEIPTS:
                steps.pop(next(iter(steps)))
            job["last_command_step"] = expected_step
            self._send_command(job, pause, "step", signature, "next\n" if token_id is None else f"{token_id}\n")
            return self._command_status(job_id, pause, False)

    def node_command(self, job_id: str, expected_pause: int, *, until_token: bool = False,
                     factor: float | None = None, expert_slot: int | None = None,
                     expert_ids: list[int] | None = None,
                     channel_ranges: list[list[int]] | None = None) -> dict[str, Any]:
        if not isinstance(expected_pause, int) or isinstance(expected_pause, bool) or expected_pause < 0:
            raise ValueError("expected_pause must be a nonnegative integer")
        if type(until_token) is not bool or (until_token and factor is not None):
            raise ValueError("until_token is a boolean resume option, separate from a modification")
        if factor is not None and (isinstance(factor, bool) or not math.isfinite(factor) or abs(factor) > 1000000):
            raise ValueError("factor must be finite and between -1000000 and 1000000")
        if expert_slot is not None and (factor is None or not isinstance(expert_slot, int)
                                       or isinstance(expert_slot, bool) or expert_slot < 0):
            raise ValueError("expert_slot must be a nonnegative integer for a modification")
        if expert_ids is not None and (factor is None or expert_slot is not None or not isinstance(expert_ids,(list,tuple)) or
                not 1<=len(expert_ids)<=64 or any(type(v) is not int or v<0 for v in expert_ids) or
                len(set(expert_ids))!=len(expert_ids)):
            raise ValueError("Use 1..64 distinct original expert IDs and no expert_slot")
        if channel_ranges is not None:
            from .channels import channel_ranges as validate_channels
            if factor is None:raise ValueError("Channel selection requires a modification factor")
            channel_ranges=validate_channels(channel_ranges)
        with self.lock:
            job = self._job(job_id)
            kind = "modify" if factor is not None else "until_token" if until_token else "continue"
            signature = self._signature({"kind": kind, "factor": float(factor) if factor is not None else None,
                                         "expert_slot": expert_slot, "expert_ids": sorted(expert_ids) if expert_ids is not None else None,
                                         "channel_ranges": channel_ranges})
            if self._retry_command(job, expected_pause, signature):
                return self._command_status(job_id, expected_pause, True)
            if job.get("pending_weight_view"):
                raise ValueError("A weight inspection is pending; collect its reply before another command")
            ready = job["ready"]
            if not self._available_pause(job, "node") or ready["pause_id"] != expected_pause:
                raise ValueError("Wait for a node pause and use its pause_id")
            if factor is not None and not ready["editable"]:
                raise ValueError("Node editing requires an allocated contiguous F32 matrix-product output and room for two full snapshots")
            if expert_slot is not None and ready.get("expert_slots") is None:
                raise ValueError("Expert slots require a routed MUL_MAT_ID node")
            if expert_slot is not None and expert_slot >= ready["expert_slots"]:
                raise ValueError("expert_slot is outside the selected expert slots")
            if expert_ids is not None:
                count=ready.get("original_expert_count")
                if type(count) is not int or count<1:raise ValueError("Expert IDs require a routed MUL_MAT_ID node")
                if any(v>=count for v in expert_ids):raise ValueError("Original expert ID is outside the model")
            command = "token\n" if until_token else "continue\n"
            if factor is not None:
                from .channels import channel_ranges as validate_channels
                width = ready.get("channel_count")
                if type(width) is not int or not 1 <= width <= 1048576 or any(
                        type(ready.get(key)) is not int or ready[key] < 0 for key in ("graph_epoch", "tensor_id")):
                    raise ValueError("Upgrade the native tracer for identity-checked modifications")
                ranges = validate_channels(channel_ranges if channel_ranges is not None else [[0, width]], width)
                packet={"factor":factor,"channel_ranges":ranges,"expected_pause":expected_pause,
                        "expected_epoch":ready["graph_epoch"],"expected_tensor_id":ready["tensor_id"]}
                if expert_ids is not None:packet["expert_ids"]=sorted(expert_ids)
                if expert_slot is not None:packet["expert_slot"]=expert_slot
                command="scale_channels "+json.dumps(packet,separators=(",",":"),allow_nan=False)+"\n"
            self._send_command(job, expected_pause, kind, signature, command)
            return self._command_status(job_id, expected_pause, False)

    def weight_view(self, job_id: str, *, expected_pause: int | None = None,
                    expert_id: int | None = None, token_row: int | None = None,
                    row_start: int = 0, row_count: int = 1,
                    column_start: int = 0, column_count: int = 32) -> dict[str, Any]:
        """Read or retry a weight snapshot. Only a current available pause has a control cursor."""
        started=time.monotonic()
        for name,value in (("expected_pause",expected_pause),("expert_id",expert_id),("token_row",token_row),
                           ("row_start",row_start),("row_count",row_count),("column_start",column_start),("column_count",column_count)):
            if value is not None and (type(value) is not int or value<0):raise ValueError(name+" must be a nonnegative integer")
        if not 1<=row_count<=4 or not 1<=column_count<=128:raise ValueError("Weight view supports 1..4 rows and 1..128 columns")
        options={"row_start":row_start,"row_count":row_count,"column_start":column_start,"column_count":column_count}
        if expert_id is not None:options["expert_id"]=expert_id
        if token_row is not None:options["token_row"]=token_row
        signature=json.dumps(options,sort_keys=True)
        with self.lock:
            job=self._job(job_id);ready=job["ready"]
            if expected_pause is None:
                if not ready or ready.get("pause_kind")!="node":raise ValueError("Pause at a live matrix-product node before inspecting its weight")
                expected_pause=ready["pause_id"]
            cache=job.setdefault("weight_views",{})
            if expected_pause in cache:
                old=cache[expected_pause]
                if old["signature"]!=signature:raise ValueError("An old inspection pause is immutable; use the current pause for another view")
                return self._weight_snapshot(job, old, True)
            if not job["interactive"] or job["process"].poll() is not None:raise ValueError("No active paused model for live weight inspection")
            pending=job.get("pending_weight_view")
            if pending:
                if pending!={"pause":expected_pause,"signature":signature}:raise ValueError("Another weight inspection is pending; wait for it")
            else:
                if not self._available_pause(job,"node") or ready["pause_id"]!=expected_pause:
                    raise ValueError("Use the current available node pause for weight inspection")
                packet={**options,"expected_pause":expected_pause,"expected_epoch":ready["graph_epoch"],"expected_tensor_id":ready["tensor_id"]}
                job["pending_weight_view"]={"pause":expected_pause,"signature":signature}
                try:
                    self._send_command(job,expected_pause,"inspect_weights",
                                       self._signature({"kind":"inspect_weights",**options}),
                                       "inspect_weights "+json.dumps(packet,separators=(",",":"))+"\n")
                except ValueError:
                    job.pop("pending_weight_view",None)
                    raise
        while time.monotonic()-started<5:
            with self.lock:
                if expected_pause in cache:
                    return self._weight_snapshot(job,cache[expected_pause],True)
            state=self.status(job_id);ready=state["debug"] or {}
            if ready.get("pause_id",-1)>expected_pause:
                if ready.get("weight_view_error"):
                    with self.lock:job.pop("pending_weight_view",None)
                    raise ValueError(ready["weight_view_error"])
                view=ready.get("weight_view")
                if view and view.get("request_pause")==expected_pause:
                    result={"job_id":job_id,"snapshot_pause_id":ready["pause_id"],"weight_view":copy.deepcopy(view),
                            "roundtrip_ms":(time.monotonic()-started)*1000}
                    with self.lock:
                        job.pop("pending_weight_view",None)
                        if expected_pause in cache:
                            return self._weight_snapshot(job,cache[expected_pause],True)
                        saved={"signature":signature,"result":result,
                               "identity":{k:view.get(k) for k in ("graph_epoch","tensor_id","activation_revision")}}
                        cache[expected_pause]=saved
                        if len(cache)>8:cache.pop(next(iter(cache)))
                        return self._weight_snapshot(job,saved,False)
            if state["state"] not in ("running","paused"):raise ValueError("Native model ended during weight inspection")
            time.sleep(.002)
        raise TimeoutError("Weight inspection remains pending; retry the same pause without sending another request")

    def _wait(self, job_id: str) -> None:
        job = self.jobs[job_id]
        try:
            job["process"].wait(timeout=job["timeout_seconds"])
        except subprocess.TimeoutExpired:
            self.cancel(job_id, reason="timeout")
        finally:
            with self.lock:
                job["ended"] = time.monotonic()
                # Completed interactive jobs retain retry receipts, not open pipes.
                # Serialize with command submission/cancellation; no live process
                # input is closed before wait() or cancellation has ended it.
                stream = job["process"].stdin
                if job["process"].poll() is not None and stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass  # a failed delivery may leave a buffered broken pipe

    def _job(self, job_id: str) -> dict[str, Any]:
        if job_id not in self.jobs:
            raise ValueError("Unknown job_id for this server session")
        return self.jobs[job_id]

    def trace_path(self, job_id: str) -> Path:
        path = self.saved[job_id] if job_id in self.saved else self._job(job_id)["trace"]
        if not path.exists():
            raise ValueError("The native tracer has not created a trace yet; check job_status.")
        return path

    def open_recording(self, file: str) -> dict[str, Any]:
        """Register a previous trace without executing or resuming the model."""
        path = Path(file)
        if not path.is_absolute():
            path = self.work / path
        path = path.resolve(strict=True)
        if not path.is_relative_to(self.work) or not path.is_file() or path.suffix != ".jsonl":
            raise ValueError("Saved trace must be a .jsonl file inside the configured work directory")
        with self.lock:
            if len(self.saved) >= 1000:
                raise ValueError("This session reached 1000 imported traces")
            handle = "saved-" + uuid.uuid4().hex
            self.saved[handle] = path
            return self.status(handle)

    def status(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            if job_id in self.saved:
                path = self.saved[job_id]
                return {"job_id": job_id, "state": "recorded", "returncode": None,
                        "trace_path": str(path), "trace_bytes": path.stat().st_size,
                        "note": "Opened a persisted trace; no model was executed or resumed."}
            job = self._job(job_id)
            code = job["process"].poll()
            if code is not None:
                job.setdefault("ended", time.monotonic())
            state = "running" if code is None else (job["stop_reason"] or ("completed" if code == 0 else "failed"))
            ready = job["ready"]
            if (code is None and ready and (ready["can_step"] or ready.get("can_resume")) and
                    ready["pause_id"] > job["last_command_pause"]):
                state = "paused"
            log_tail = ""
            if job["log"].exists():
                with job["log"].open("rb") as source:
                    source.seek(max(0, job["log"].stat().st_size - 8192))
                    log_tail = source.read(8192).decode("utf-8", errors="replace")
            extra = {"continuation": copy.deepcopy(job["continuation"])} if "continuation" in job else {}
            return {**extra, "job_id": job_id, "state": state, "returncode": code,
                    "elapsed_seconds": round(job.get("ended", time.monotonic()) - job["started"], 3),
                    "trace_path": str(job["trace"]), "log_path": str(job["log"]),
                    "trace_bytes": job["trace"].stat().st_size if job["trace"].exists() else 0,
                    "debug": ready, "interactive": job["interactive"],
                    "log_tail": log_tail}

    def cancel(self, job_id: str, reason: str = "cancelled") -> dict[str, Any]:
        with self.lock:
            job = self._job(job_id)
            process = job["process"]
            if job.get("continuation", {}).get("state") == "running":
                job.setdefault("_continuation_cancel_requested", reason)
            if process.poll() is None:
                job["stop_reason"] = reason
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
                job["ended"] = time.monotonic()
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass  # an exited child may have already broken the input pipe
            return self.status(job_id)

    def close(self) -> None:
        for job_id in list(self.jobs):
            self.cancel(job_id, reason="server_shutdown")
