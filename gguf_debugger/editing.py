"""Experimental persistent output-weight editing from verified completion traces.

This is a constrained linear readout baseline, not ROME/MEMIT and not a
localization claim. References define training constraints; inference uses
the exported LoRA matrices and fresh hidden states with no answer lookup.
"""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from .expert_bundle import _string
from .logits import _read_index, _read_row
from .reader import GGUF
from .rewrite import _output_model
from .traces import _read_activation, iter_events


def completion_diagnosis(trace):
    path, run, rows, sidecar, _ = _read_index(trace)
    terminal = run.get("eot_token_id", -1)
    if terminal < 0:
        terminal = run.get("eos_token_id", -1)
    targets = [*run["replay_token_ids"], terminal]
    if run.get("interactive") or not 0 <= terminal < run["tokenizer"]["vocab_size"]:
        raise ValueError("Use a completed teacher-forced trace with explicit EOS/EOT metadata")
    result = []
    with sidecar.open("rb") as handle:
        for row, target in zip(rows, targets):
            values = _read_row(handle, row["vocab_size"], run["tensor_data_byte_order"])
            if not all(math.isfinite(x) for x in values):
                raise ValueError("Nonfinite logits are unsuitable for repair diagnostics")
            best = max(range(len(values)), key=values.__getitem__)
            other = max(values[i] for i in range(len(values)) if i != target)
            maximum = max(values)
            logsum = maximum + math.log(math.fsum(math.exp(x-maximum) for x in values))
            result.append({"input_position": row["input_position"], "phase": row["phase"],
                           "target_token_id": target, "argmax_token_id": best,
                           "target_rank": 1+sum(value > values[target] for value in values),
                           "target_logit": values[target], "target_margin": values[target]-other,
                           "target_log_probability": values[target]-logsum})
    return {"source_run": run["run_id"], "trace": str(path), "rows": result,
            "first_divergence": next((i for i, row in enumerate(result) if row["argmax_token_id"] != row["target_token_id"]), None),
            "teacher_forced_nll": -math.fsum(row["target_log_probability"] for row in result)/len(result),
            "scope": "conditional scores on the supplied correct prefix; free generation must be evaluated separately"}


def _solve(matrix, rhs):
    n = len(matrix)
    work = [list(row)+[value] for row, value in zip(matrix, rhs)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(work[row][col]))
        if abs(work[pivot][col]) < 1e-12:
            raise ValueError("Singular edit constraints; use fewer conflicting states or stronger regularization")
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [value/scale for value in work[col]]
        for row in range(n):
            if row != col:
                scale = work[row][col]
                work[row] = [a-scale*b for a, b in zip(work[row], work[col])]
    return [row[-1] for row in work]


def _hidden_states(path, run):
    snapshots = {}
    for index, event in enumerate(iter_events(path, max_scan_bytes=1024**3)):
        if event.get("event") == "debug_edit":
            raise ValueError("Activation-edited sessions are not readout training/explanation data")
        if event.get("event") != "tensor" or event.get("name") != "result_norm": continue
        key = (event["phase"], event["token_position_end_exclusive"]-1)
        if key in snapshots: raise ValueError("Duplicate final hidden-state snapshots")
        shape = event.get("shape", [])
        if (event.get("run_id") != run["run_id"] or event.get("dtype") != "f32" or
                len(shape) != 4 or shape[1:] != [1, 1, 1] or not 1 <= shape[0] <= 4096 or
                event.get("capture_partial") or event.get("captured_bytes") != shape[0]*4 or
                event.get("capture_layout") != "ggml_logical_axis_0_fastest"):
            raise ValueError("Complete single-row F32 result_norm snapshots are required")
        hidden = _read_activation(path, index, event, run["tensor_data_byte_order"], 0, shape[0])["values"]
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in hidden):
            raise ValueError("Final hidden states must be finite")
        snapshots[key] = hidden
    return snapshots


def fit_readout_edit(edit_traces, preserve_traces, output, margin=2.0, ridge=1e-6, edit_policy="margin"):
    if not edit_traces or len(edit_traces)+len(preserve_traces) > 16:
        raise ValueError("Supply edit traces and at most sixteen total training/preservation traces")
    if not math.isfinite(margin) or not 0 < margin <= 20 or not math.isfinite(ridge) or not 1e-10 <= ridge <= .1:
        raise ValueError("margin must be (0,20] and ridge 1e-10..0.1")
    if edit_policy not in ("margin","divergent"): raise ValueError("edit_policy must be margin or divergent")
    points, tokenizer, arch, vocabulary, width, source_runs = [], None, None, None, None, []
    base_signature = None
    for role, traces in (("edit", edit_traces), ("preserve", preserve_traces)):
        for trace in traces:
            path, run, rows, _, current_tokenizer = _read_index(trace)
            if run.get("adapter_files"):
                raise ValueError("Refit edits jointly from an unadapted base instead of stacking fitted readout edits")
            diagnosis = completion_diagnosis(path)
            source_runs.append({"run_id": run["run_id"], "role": role})
            if tokenizer is None:
                tokenizer, arch, vocabulary = current_tokenizer, run["architecture"], run["tokenizer"]["vocab_size"]
                base_signature = run["source_files"]
            if current_tokenizer != tokenizer or run["architecture"] != arch or run["source_files"] != base_signature:
                raise ValueError("All edit/preservation traces must share base weights, tokenizer and architecture")
            snapshots = _hidden_states(path, run)
            for row, score in zip(rows, diagnosis["rows"]):
                hidden = snapshots.get((row["phase"], row["input_position"]))
                if hidden is None or width is not None and len(hidden) != width:
                    raise ValueError("Missing or incompatible result_norm snapshot for a logits row")
                width = len(hidden)
                norm = math.sqrt(math.fsum(value*value for value in hidden))
                if norm < 1e-12:
                    raise ValueError("Zero hidden states cannot define a readout edit")
                points.append({"hidden": hidden, "unit": [value/norm for value in hidden], "norm": norm,
                               "role": role, "target": score["target_token_id"],
                               "source": {"run_id":run["run_id"], "phase":row["phase"], "input_position":row["input_position"],
                                          "target_token_id":score["target_token_id"]},
                               "boost": max(0.0, margin-score["target_margin"]) if role == "edit" and
                                   (edit_policy == "margin" or score["argmax_token_id"] != score["target_token_id"]) else 0.0})
    n = len(points)
    if not 1 <= n <= 64 or vocabulary*4*min(n, 32) > 32*1024*1024:
        raise ValueError("Edit constraints or adapter bytes exceed their bounds")
    edits = [i for i, point in enumerate(points) if point["boost"] > 0]
    if any(not math.isfinite(point["boost"]) or point["boost"] > 1e6 for point in points):
        raise ValueError("Required logit correction exceeds the experimental numeric bound")
    if not edits:
        return {"status": "no_edit_needed", "reason": "No edit is required by the selected policy", "edit_policy":edit_policy}
    if len(edits) > 32:
        raise ValueError("Readout rank exceeds 32")
    gram = [[math.fsum(a*b for a, b in zip(p["unit"], q["unit"])) + (ridge if i == j else 0)
             for j, q in enumerate(points)] for i, p in enumerate(points)]
    columns = []
    for edit in edits:
        coefficients = _solve(gram, [float(i == edit) for i in range(n)])
        columns.append([math.fsum(points[i]["unit"][d]*coefficients[i] for i in range(n))/points[edit]["norm"]
                        for d in range(width)])
    rank = len(columns)
    weights_a = array("f", (value for column in columns for value in column))
    weights_b = array("f", [0])*(vocabulary*rank)
    for col, edit in enumerate(edits):
        weights_b[points[edit]["target"]*rank+col] = points[edit]["boost"]
    # Measure the actual F32 adapter matrices, including leakage onto protected states.
    preservation_delta = 0.0
    for point in points:
        if point["role"] == "preserve":
            coefficients = [math.fsum(a*b for a, b in zip(point["hidden"], weights_a[c*width:(c+1)*width])) for c in range(rank)]
            for token in {points[i]["target"] for i in edits}:
                preservation_delta = max(preservation_delta, abs(math.fsum(coefficients[c]*weights_b[token*rank+c] for c in range(rank))))
    if sys.byteorder != "little":
        weights_a.byteswap(); weights_b.byteswap()
    metadata = {"general.type": "adapter", "general.architecture": arch, "adapter.type": "lora",
                "debugger.edit.method": "constrained_readout_v1", "debugger.edit.source_runs": json.dumps(source_runs),
                "debugger.edit.tokenizer_sha256": tokenizer,
                "debugger.edit.hyperparameters": json.dumps({"margin": margin, "ridge": ridge, "edit_policy":edit_policy}),
                "debugger.edit.columns": json.dumps([points[i]["source"] for i in edits]),
                "debugger.edit.scope": "experimental final output projection; evaluate free generation and regressions"}
    tensors = [("output.weight.lora_a", [width, rank], weights_a.tobytes()),
               ("output.weight.lora_b", [rank, vocabulary], weights_b.tobytes())]
    output = Path(output).expanduser().absolute()
    with _output_model(output) as handle:
        handle.write(struct.pack("<4sIQQ", b"GGUF", 3, 2, len(metadata)+1))
        for key, value in metadata.items():
            handle.write(_string(key)+struct.pack("<I", 8)+_string(value))
        handle.write(_string("adapter.lora.alpha")+struct.pack("<If", 6, float(rank)))
        offsets, position = [], 0
        for name, shape, raw in tensors:
            position = (position+31)//32*32; offsets.append(position)
            handle.write(_string(name)+struct.pack("<I2QIQ", 2, *shape, 0, position)); position += len(raw)
        handle.write(bytes((-handle.tell())%32)); start = handle.tell()
        for (_, _, raw), offset in zip(tensors, offsets):
            handle.write(bytes(start+offset-handle.tell())); handle.write(raw)
    with output.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()
    return {"status": "experimental", "output": str(output), "bytes": output.stat().st_size, "sha256": digest,
            "rank": rank, "constraint_states": n, "edit_states": len(edits), "source_runs": source_runs,
            "column_sources": [points[i]["source"] for i in edits],
            "hyperparameters": {"margin": margin, "ridge": ridge, "edit_policy":edit_policy},
            "preservation_max_abs_delta_on_fit_states": preservation_delta,
            "requires_validation": ["free generation", "preservation regressions", "paraphrases", "held-out tasks", "CPU and Metal"],
            "scope": metadata["debugger.edit.scope"]}
