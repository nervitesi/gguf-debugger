"""Compare full logits from independent, fixed-token inference runs."""
from __future__ import annotations

from array import array
from contextlib import ExitStack
import math
from pathlib import Path
import sys

from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events

MAX_LOGIT_BYTES = 64 * 1024 * 1024
MATCHED_CONFIG = (
    "llama_commit", "ggml_commit", "ggml_version", "architecture",
    "gpu_layers_requested", "available_backend_devices", "threads",
    "ctx_size", "batch_size", "ubatch_size", "flash_attention",
    "tracing_enabled", "chat_template_applied", "chat_template", "tokenizer",
    "host_experts_requested", "moe_cache_bytes_requested", "model_load_mode_requested",
    "model_lazy_mode_requested", "filters", "max_events", "max_tensor_bytes",
    "max_samples", "max_total_bytes", "save_tensor_data", "compare_prefill_logits",
    "interactive", "breakpoints", "stop_at_eog",
    "defer_routing_capture",
    "route_guard_mode",
)


def _config_value(run,key):
    if key == "route_guard_mode": return run.get(key, "immediate")
    # Historical recordings used neither interactive EOG stopping nor deferred routing.
    return run.get(key,False) if key in ("stop_at_eog","defer_routing_capture") else run.get(key)


def _read_index(trace):
    path = Path(trace).expanduser().resolve(strict=True)
    events = iter_events(path, max_scan_bytes=1024 * 1024 * 1024)
    run = next(events, None)
    if not run or run.get("event") != "run" or (run.get("n_predict") != 0 and not run.get("interactive")):
        raise ValueError("Expected a native run with fixed replay or prefill only")
    if not isinstance(run.get("tokenizer"), dict) or not run.get("source_files") or not run.get("prompt_token_ids"):
        raise ValueError("Expected a trace with tokenizer and source file metadata")
    targets = [run["prompt_token_ids"][-1], *run["replay_token_ids"]]
    vocab = run["tokenizer"]["vocab_size"]
    endian = run.get("tensor_data_byte_order")
    sidecar = Path(f"{path}.logits.bin")
    if (run.get("logits_file") != sidecar.name or sidecar.is_symlink() or endian not in ("little", "big")
            or not isinstance(vocab, int) or vocab <= 0 or len(targets) * vocab * 4 > MAX_LOGIT_BYTES):
        raise ValueError("Missing or invalid logits sidecar metadata")
    rows = []
    summary = None
    stopped_at_eog = False
    for event in events:
        if run.get("interactive") and event.get("event") == "token":
            if stopped_at_eog: raise ValueError("Interactive generation continued after its terminal EOG")
            if run.get("stop_at_eog") and event.get("is_eog"):
                stopped_at_eog = True
                continue
            targets.append(event["token_id"])
            if len(targets) * vocab * 4 > MAX_LOGIT_BYTES:
                raise ValueError("Logits exceed the scan limit")
        elif event.get("event") == "logits":
            step = len(rows)
            if (step >= len(targets) or event.get("input_token_id") != targets[step]
                    or event.get("phase") != ("prefill" if step == 0 else "decode")
                    or event.get("input_position") != run["prompt_token_count"] - 1 + step
                    or event.get("offset_bytes") != step * vocab * 4 or event.get("vocab_size") != vocab):
                raise ValueError("Logits rows do not match the recorded input sequence")
            rows.append(event)
        elif event.get("event") == "summary":
            summary = event
    if not summary or summary.get("status") != "completed" or len(rows) != len(targets):
        raise ValueError("Logits trace did not finish all rows")
    if run.get("stop_at_eog") and (stopped_at_eog != (summary.get("stop_reason")=="eog")):
        raise ValueError("Interactive EOG stopping does not match the recorded terminal token")
    if sidecar.stat().st_size != len(rows) * vocab * 4:
        raise ValueError("Logits sidecar has the wrong size")
    source = run["source_files"][0]
    model_path = Path(source["path"])
    if source.get("stat") is not None and source_stat(model_path) != source["stat"]:
        raise ValueError(f"Model file changed since inference: {model_path}")
    with GGUF(model_path) as model:
        if model.size_bytes != source["size_bytes"]:
            raise ValueError(f"Model file size changed since inference: {model_path}")
        tokenizer = model.tokenizer_fingerprint()
    for adapter in run.get("adapter_files", []):
        adapter_path = Path(adapter["path"])
        if source_stat(adapter_path) != adapter.get("stat") or adapter_path.stat().st_size != adapter.get("size_bytes"):
            raise ValueError(f"Adapter changed since inference: {adapter_path}")
    return path, run, rows, sidecar, tokenizer


def _read_row(handle, vocab, endian):
    raw = handle.read(vocab * 4)
    if len(raw) != vocab * 4:
        raise ValueError("Truncated logits sidecar")
    values = array("f", raw)
    if sys.byteorder != endian:
        values.byteswap()
    return values


def _delta_metrics(deltas):
    finite = different = 0
    maximum = absolute = squared = 0.0
    for delta in deltas:
        if not math.isfinite(delta):
            continue
        finite += 1
        different += delta != 0
        maximum = max(maximum, abs(delta))
        absolute += abs(delta)
        squared += delta * delta
    return {"finite_count": finite, "different_finite_count": different,
            "max_abs": maximum if finite else None, "mean_abs": absolute / finite if finite else None,
            "rmse": math.sqrt(squared / finite) if finite else None}


def _argmax(values):
    return max((i for i, value in enumerate(values) if math.isfinite(value)),
               key=values.__getitem__, default=None)


def compare_runs(reference, candidates, *, interaction=False):
    candidates = tuple(candidates)
    if not 1 <= len(candidates) <= 3 or (interaction and len(candidates) != 3):
        raise ValueError("Compare one to three candidates. Interaction requires A, B and combined A+B")
    sources = [_read_index(trace) for trace in (reference, *candidates)]
    _, baseline, rows, _, tokenizer = sources[0]
    for path, run, other_rows, _, other_tokenizer in sources[1:]:
        if other_tokenizer != tokenizer or any(_config_value(run,key) != _config_value(baseline,key) for key in MATCHED_CONFIG):
            raise ValueError(f"Tokenizer or runtime configuration differs: {path}")
        if any(run[key] != baseline[key] for key in ("prompt_token_ids", "replay_token_ids")):
            raise ValueError(f"Fixed input token sequence differs: {path}")
        if [row["input_token_id"] for row in rows] != [row["input_token_id"] for row in other_rows]:
            raise ValueError(f"Recorded input token sequence differs: {path}. Force matching tokens for a controlled comparison")

    result = []
    with ExitStack() as stack:
        handles = [stack.enter_context(source[3].open("rb")) for source in sources]
        for row in rows:
            vectors = [_read_row(handle, row["vocab_size"], source[1]["tensor_data_byte_order"])
                       for handle, source in zip(handles, sources)]
            base, *variants = vectors
            metrics = []
            best = _argmax(base)
            for variant in variants:
                comparison = _delta_metrics(b - a for a, b in zip(base, variant))
                comparison["nonfinite_mismatches"] = sum(
                    (not math.isfinite(a) or not math.isfinite(b)) and
                    a != b and not (math.isnan(a) and math.isnan(b)) for a, b in zip(base, variant))
                comparison["argmax_token_id"] = _argmax(variant)
                comparison["logit_at_reference_argmax"] = variant[best] if best is not None else None
                metrics.append(comparison)
            item = {k: row[k] for k in ("phase", "input_position", "input_token_id", "vocab_size")}
            item["reference_argmax_token_id"] = best
            item["reference_argmax_logit"] = base[best] if best is not None else None
            item["candidates"] = metrics
            if interaction:
                # Four matched runs: E(A+B) - E(A) - E(B) + E(reference).
                item["interaction"] = _delta_metrics(joint - a - b + ref for ref, a, b, joint in zip(*vectors))
            result.append(item)
    return {"reference": str(sources[0][0]), "candidates": [str(source[0]) for source in sources[1:]],
            "tokenizer_sha256": tokenizer, "rows": result}


def compare_observation(observed, control):
    """Compare every fixed-input logit, changing only tensor observation/persistence."""
    sources = [_read_index(trace) for trace in (observed, control)]
    left, right = (source[1] for source in sources)
    if not left.get("tracing_enabled") or right.get("tracing_enabled"):
        raise ValueError("Expected tracing on for observed and off for control")
    matched = set(MATCHED_CONFIG) - {"tracing_enabled", "save_tensor_data"}
    matched.update(("source_files", "adapter_files", "prompt_token_ids", "replay_token_ids",
                    "gate_key_execution", "gate_key_activation", "sampling"))
    if sources[0][4] != sources[1][4] or any(_config_value(left, k) != _config_value(right, k) for k in matched):
        raise ValueError("Observation control changed weights, inputs or runtime configuration")
    row_keys = ("phase", "input_position", "input_token_id", "vocab_size")
    if [tuple(row[k] for k in row_keys) for row in sources[0][2]] != [
            tuple(row[k] for k in row_keys) for row in sources[1][2]]:
        raise ValueError("Observation control changed the computed input sequence")
    for source in sources:
        for model in source[1]["source_files"]:
            if model.get("stat") is None or source_stat(Path(model["path"])) != model["stat"]:
                raise ValueError("Observation control requires unchanged source file identities")
        if any(e.get("event") in ("debug_edit", "debug_edit_skipped") for e in iter_events(source[0])):
            raise ValueError("Observation controls must have no activation edits")
    rows = []
    with sources[0][3].open("rb") as a, sources[1][3].open("rb") as b:
        for step, row in enumerate(sources[0][2]):
            x, y = (_read_row(handle, row["vocab_size"], source[1]["tensor_data_byte_order"])
                    for handle, source in zip((a, b), sources))
            if any(not math.isfinite(v) for vector in (x, y) for v in vector):
                raise ValueError("Nonfinite observation-control logits")
            rows.append({"prediction_step": step, "phase": row["phase"], "input_position": row["input_position"],
                         "input_token_id": row["input_token_id"], **_delta_metrics(v-u for u, v in zip(x, y)),
                         "observed_argmax_token_id": _argmax(x), "control_argmax_token_id": _argmax(y),
                         "same_argmax": _argmax(x) == _argmax(y)})
    return {"observed": str(sources[0][0]), "control": str(sources[1][0]),
            "tokenizer_sha256": sources[0][4], "rows": rows,
            "max_abs": max(row["max_abs"] for row in rows),
            "all_argmax_identical": all(row["same_argmax"] for row in rows),
            "scope": "Same frozen weights and fixed input, with and without tensor observation. No response-quality or causal-attribution claim."}
