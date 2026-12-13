"""Export a connected, single-token Qwen2MoE FFN with its observed experts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from .expert_bundle import _activation, _write_bundle, write_expert_bundle
from .provenance import source_stat
from .reader import GGUF
from .logits import _read_index, _read_row
from .traces import iter_events

MAX_FFN_BYTES = 128 * 1024 * 1024
STAGES = ("ffn_norm", "ffn_moe_logits", "ffn_moe_probs", "ffn_moe_weights",
          "ffn_moe_gate", "ffn_moe_up", "ffn_moe_swiglu", "ffn_moe_down",
          "ffn_moe_weighted", "ffn_moe_out", "ffn_gate", "ffn_up", "ffn_swiglu",
          "ffn_shexp_gate_inp", "ffn_shexp_gate", "ffn_shexp", "ffn_shexp_out", "ffn_out")


def write_ffn_bundle(trace_path, model_path, output, epoch, block, output_tokens=None):
    """References are comparison targets. Only ffn_inp is a replay input."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (epoch, block)):
        raise ValueError("epoch and block must be non-negative integers")
    if output_tokens is not None and (not isinstance(output_tokens,(list,tuple)) or not 1<=len(output_tokens)<=32 or
            any(type(v) is not int or v<0 for v in output_tokens) or len(set(output_tokens))!=len(output_tokens)):
        raise ValueError("Use 1..32 distinct output token IDs")
    if output_tokens is not None:
        output_tokens = tuple(output_tokens)
    trace = Path(trace_path).expanduser().resolve(strict=True)
    model_path = Path(model_path).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    sidecar = Path(f"{trace}.data.bin")
    if sidecar.is_symlink():
        raise ValueError("Tensor sidecar symlinks are unsupported")
    events = iter_events(trace, max_scan_bytes=1024 * 1024 * 1024)
    run = next(events, {})
    sources = run.get("source_files", [])
    if (run.get("event") != "run" or run.get("tensor_data_byte_order") != "little" or len(sources) != 1
            or Path(sources[0]["path"]).resolve() != model_path or sources[0].get("stat") != source_stat(model_path)):
        raise ValueError("Expected an unchanged single model from a little-endian native trace")
    if run.get("adapter_files"):raise ValueError("FFN bundles require source weights without adapters")
    selected = {}
    wanted = {f"{name}-{block}" for name in (*STAGES, "ffn_inp", "ffn_moe_topk")}
    if output_tokens is not None:wanted.update((f"l_out-{block}","result_norm"))
    for index, row in enumerate(events, start=1):
        if (row.get("event") == "tensor" and row.get("run_id") == run.get("run_id")
                and row.get("graph_epoch") == epoch and row.get("phase") in ("prefill","decode")):
            name = row.get("name", "")
            if name in wanted:
                if name in selected:
                    raise ValueError("Duplicate stage snapshots, including edited traces, are unsupported")
                selected[name] = (index, row)
    def stage(name):
        found = selected.get(f"{name}-{block}")
        if not found:
            raise ValueError(f"Missing complete single-row stage {name}-{block}")
        return found
    phases={row[1]["phase"] for row in selected.values()}
    if len(phases)!=1:raise ValueError("FFN stages must have one unambiguous prefill/decode phase")
    phase=next(iter(phases))

    # Require the architecture's named dependency chain, not merely matching shapes.
    links = {"ffn_moe_up": ("ffn_norm",), "ffn_moe_swiglu": ("ffn_moe_gate", "ffn_moe_up"),
             "ffn_moe_down": ("ffn_moe_swiglu", "ffn_moe_topk"),
             "ffn_moe_weighted": ("ffn_moe_down", "ffn_moe_weights"),
             "ffn_swiglu": ("ffn_gate", "ffn_up"), "ffn_shexp": ("ffn_swiglu",),
             "ffn_shexp_out": ("ffn_shexp", "ffn_shexp_gate"),
             "ffn_out": ("ffn_moe_out", "ffn_shexp_out")}
    for target, parents in links.items():
        names = {source["name"].removesuffix(" (reshaped)") for source in stage(target)[1].get("sources", [])}
        if any(f"{parent}-{block}" not in names for parent in parents):
            raise ValueError(f"Unsupported dependency chain at {target}")

    tensors, references = [], {}
    def raw_tensor(name, row):
        raw = _activation(sidecar, row, row["shape"])
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("A single-token FFN activation must fit within 2 MiB")
        tensors.append((name, row["shape"], 0, len(raw), lambda handle, raw=raw: handle.write(raw)))

    with GGUF(model_path) as model, TemporaryDirectory(prefix=".ffn-block-", dir=Path(output).expanduser().absolute().parent) as directory:
        if model._meta_scalar("general.architecture") != "qwen2moe":
            raise ValueError("Connected FFN replay currently supports qwen2moe only")
        epsilon = model._meta_scalar("qwen2moe.attention.layer_norm_rms_epsilon")
        if not isinstance(epsilon, (float, int)) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Missing finite positive RMS normalization epsilon")
        inp = stage("ffn_inp")[1]
        if len(inp["shape"]) != 4 or inp["shape"][1:] != [1, 1, 1]:
            raise ValueError("A single-row prefill/decode FFN is required")
        raw_tensor("input", inp)
        for name in STAGES:
            index, row = stage(name)
            raw_tensor("ref." + name, row)
            references[name] = index
        # Copy the original router, normalization and shared expert weights unchanged.
        for short in ("ffn_norm", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp"):
            weight = model.tensor(f"blk.{block}.{short}.weight")
            if weight["nbytes"] is None:
                raise ValueError("Unsupported weight representation")
            def copy(handle, weight=weight):
                model.copy_bytes(handle, weight["file_offset"], weight["nbytes"])
            tensors.append((short, weight["dimensions"], weight["type_id"], weight["nbytes"], copy))
        original_ids = None
        for part_name in ("gate", "up", "down"):
            index, _ = stage("ffn_moe_" + part_name)
            part = Path(directory) / f"{part_name}.gguf"
            entry = write_expert_bundle(trace, model_path, part, index)
            if original_ids is None:
                original_ids = entry["expert_ids"]
            if entry["expert_ids"] != original_ids:
                raise ValueError("FFN operations must use the same expert IDs in the same slot order")
            with GGUF(part) as component:
                weight = component.tensor("experts")
            def copy(handle, part=part, weight=weight):
                with GGUF(part) as component:
                    component.copy_bytes(handle, weight["file_offset"], weight["nbytes"])
            tensors.append(("experts." + part_name, weight["dimensions"], weight["type_id"], weight["nbytes"], copy))
        metadata = {"general.name": "Connected observed Qwen2MoE FFN block",
                    "ffn_replay.schema": "1", "ffn_replay.source_run": run["run_id"],
                    "ffn_replay.epoch": str(epoch), "ffn_replay.block": str(block),
                    "ffn_replay.phase":phase,
                    "ffn_replay.epsilon": str(epsilon),
                    "ffn_replay.original_expert_ids": json.dumps(list(dict.fromkeys(original_ids))),
                    "ffn_replay.observed_slot_ids": json.dumps(original_ids),
                    "ffn_replay.references": json.dumps(references),
                    "ffn_replay.scope": "single-token FFN; router recomputed; missing expert routes rejected; no attention or language generation"}
        if output_tokens is not None:
            if block!=model._meta_scalar("qwen2moe.block_count")-1:raise ValueError("Output projection requires the final block")
            if any(t["name"].startswith("output.") and t["name"]!="output.weight" for t in model.tensors(pattern="output.",limit=50)["items"]):
                raise ValueError("Auxiliary output tensors require an explicit projection policy")
            for key,name in ((f"l_out-{block}","l_out"),("result_norm","result_norm")):
                if key not in selected:raise ValueError(f"Capture the final projection stage {key}")
                index,row=selected[key]
                if row["shape"]!=inp["shape"]:raise ValueError("Final projection must contain the same single row")
                raw_tensor("ref."+name,row);references[name]=index
            norm=model.tensor("output_norm.weight");head=model.tensor("output.weight")
            if head["n_dimensions"]!=2 or head["dimensions"][0]!=inp["shape"][0] or head["nbytes"] is None:
                raise ValueError("Unsupported separate output projection")
            width,vocab=head["dimensions"]
            if any(token>=vocab for token in output_tokens):raise ValueError("Output token ID outside vocabulary")
            if norm["dimensions"]!=[width] or norm["nbytes"] is None:raise ValueError("Invalid output normalization")
            if head["nbytes"] % vocab:raise ValueError("Output rows must have a fixed byte stride")
            def copy_norm(handle):model.copy_bytes(handle,norm["file_offset"],norm["nbytes"])
            tensors.append(("output_norm",norm["dimensions"],norm["type_id"],norm["nbytes"],copy_norm))
            row_bytes=head["nbytes"]//vocab
            def copy_head(handle):
                for token in output_tokens:model.copy_bytes(handle,head["file_offset"]+token*row_bytes,row_bytes)
            tensors.append(("output_rows",[width,len(output_tokens)],head["type_id"],row_bytes*len(output_tokens),copy_head))
            index=_read_index(trace)
            position=inp["token_position_end_exclusive"]-1
            logit=next((row for row in index[2] if row["phase"]==phase and row["input_position"]==position),None)
            if logit is None:raise ValueError("Saved full logits must match the single-row FFN position")
            with index[3].open("rb") as handle:
                handle.seek(logit["offset_bytes"]);values=_read_row(handle,vocab,index[1]["tensor_data_byte_order"])
            raw=struct.pack(f"<{len(output_tokens)}f",*(values[token] for token in output_tokens))
            if not all(math.isfinite(values[token]) for token in output_tokens):raise ValueError("Nonfinite output references")
            tensors.append(("ref.output_rows",[len(output_tokens),1],0,len(raw),lambda handle,raw=raw:handle.write(raw)))
            metadata.update({"ffn_replay.output_token_ids":json.dumps(list(output_tokens)),"ffn_replay.vocab_size":str(vocab),
                             "ffn_replay.references":json.dumps(references),
                             "ffn_replay.scope":"single-row final FFN and selected logits recomputed from ffn_inp; no attention or text generation"})
        _write_bundle(output, metadata, tensors, MAX_FFN_BYTES)
    return {"output": str(Path(output).absolute()), "bytes": Path(output).stat().st_size,
            "epoch": epoch, "block": block, "source_run": run["run_id"], "expert_ids": original_ids,
            "phase":phase,"output_token_ids":list(output_tokens) if output_tokens is not None else None,
            "reference_stages": references, "scope": metadata["ffn_replay.scope"],
            "external_activation_inputs": ["ffn_inp"], "router": "recomputed from input and full router weights"}
