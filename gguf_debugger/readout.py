"""Verify and explain a sparse persistent readout edit against actual logits."""
from __future__ import annotations

from array import array
from io import BytesIO
import json
import math
from pathlib import Path
import sys

from .editing import _hidden_states, completion_diagnosis
from .logits import _read_index, _read_row, compare_runs
from .path_model import _text
from .reader import GGUF


def explain_readout(reference, candidate):
    comparison = compare_runs(reference, [candidate])
    base, edited = _read_index(reference), _read_index(candidate)
    if (base[1].get("adapter_files") or len(edited[1].get("adapter_files", [])) != 1 or
            base[1]["source_files"] != edited[1]["source_files"] or len(base[2]) > 64):
        raise ValueError("Use the same base with no adapter and one readout adapter, at most 64 saved logits rows")
    adapter_path = Path(edited[1]["adapter_files"][0]["path"])
    with GGUF(adapter_path) as model:
        if (not model.validate()["complete"] or model.tensor_count != 2 or
                model._meta_scalar("debugger.edit.method") != "constrained_readout_v1" or
                model._meta_scalar("general.architecture") != edited[1]["architecture"]):
            raise ValueError("Explanation requires a constrained_readout_v1 adapter containing only output LoRA weights")
        a, b = (model.tensor("output.weight.lora_"+name) for name in ["a", "b"])
        if len(a["dimensions"]) != 2 or len(b["dimensions"]) != 2: raise ValueError("Invalid readout matrix rank")
        width, rank = a["dimensions"]; inner, vocab = b["dimensions"]
        if (not 1 <= rank <= 32 or not 1 <= width <= 4096 or rank != inner or
                vocab != base[1]["tokenizer"]["vocab_size"] or model._meta_scalar("adapter.lora.alpha") != rank or
                a["type_id"] != 0 or b["type_id"] != 0 or a["nbytes"]+b["nbytes"] > 32*1024*1024):
            raise ValueError("Readout matrix shape, scale or byte bound is unsupported")
        matrices = []
        for tensor in [a, b]:
            buffer = BytesIO(); model.copy_bytes(buffer, tensor["file_offset"], tensor["nbytes"])
            values = array("f", buffer.getvalue())
            if sys.byteorder != "little": values.byteswap()
            if not all(math.isfinite(v) for v in values): raise ValueError("Nonfinite readout weights")
            matrices.append(values)
        columns = json.loads(_text(model, "debugger.edit.columns")) if "debugger.edit.columns" in model.metadata_value_ranges() else None
        if columns is not None and (not isinstance(columns,list) or len(columns) != rank):
            raise ValueError("Invalid readout column provenance")
    wa, wb = matrices
    active = {token for token in range(vocab) if any(wb[token*rank+c] != 0 for c in range(rank))}
    if len(active) > rank: raise ValueError("Expected the fitter's sparse readout rows")
    snapshots = [_hidden_states(item[0], item[1]) for item in [base, edited]]
    diagnosis = completion_diagnosis(candidate)
    results, maximum = [], 0.0
    with base[3].open("rb") as original, edited[3].open("rb") as changed:
        for row, score, delta in zip(base[2], diagnosis["rows"], comparison["rows"]):
            key = (row["phase"], row["input_position"])
            hidden, check = (states.get(key) for states in snapshots)
            if hidden is None or len(hidden) != width or hidden != check:
                raise ValueError("Identical complete final hidden states are required to isolate the readout")
            coefficients = [math.fsum(hidden[d]*wa[c*width+d] for d in range(width)) for c in range(rank)]
            before = _read_row(original,vocab,base[1]["tensor_data_byte_order"])
            after = _read_row(changed,vocab,edited[1]["tensor_data_byte_order"])
            if not all(math.isfinite(v) for values in (before,after) for v in values): raise ValueError("Nonfinite logits")
            predicted = {token:math.fsum(coefficients[c]*wb[token*rank+c] for c in range(rank)) for token in active}
            error = max(abs(after[i]-before[i]-predicted.get(i,0.0)) for i in range(vocab))
            maximum = max(maximum,error)
            focus = sorted({score["target_token_id"],score["argmax_token_id"],delta["reference_argmax_token_id"]})
            results.append({"phase":row["phase"],"input_position":row["input_position"],
                "target_token_id":score["target_token_id"],"baseline_argmax":delta["reference_argmax_token_id"],
                "candidate_argmax":score["argmax_token_id"],"max_abs_reconstruction_error":error,
                "tokens":[{"token_id":token,"baseline_logit":before[token],"candidate_logit":after[token],
                           "observed_delta":after[token]-before[token],"predicted_delta":predicted.get(token,0.0),
                           "column_contributions":[coefficients[c]*wb[token*rank+c] for c in range(rank)]} for token in focus]})
    return {"adapter":str(adapter_path),"rank":rank,"column_sources":columns,"rows":results,
            "max_abs_reconstruction_error":maximum,"decomposition_validated":maximum <= 1e-3,
            "validation_abs_tolerance":1e-3,
            "scope":"verified final-projection delta B(Ah) on fixed correct prefixes; no arithmetic-mechanism localization or free-answer correctness claim"}
