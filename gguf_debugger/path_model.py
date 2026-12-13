"""Pack observed expert matrices with the complete Qwen2MoE model scaffold.

The compact GGUF has a distinct architecture and executes directly with the
project's opt-in loader. Optional materialization adapts matrices to the
stock model's tensor shapes. Both paths validate original routing IDs before
expert products; the compact path stores no holes for missing matrices.
"""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import struct

from .expert_bundle import _string
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model, _align
from .traces import _read_activation, iter_events

ARCH = "qwen2moe_path"
PREFIX = "debugger.path."
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\Z")
TOPK = re.compile(r"ffn_moe_topk-(\d+)\Z")
MAX_MODEL_BYTES = 16 * 1024**3


def _all_tensors(model):
    return [tensor for offset in range(0, model.tensor_count, 1000)
            for tensor in model.tensors(offset=offset, limit=1000)["items"]]


def _text(model, name):
    kind, start, end = model.metadata_value_ranges().get(name, (None, 0, 0))
    if kind != 8 or not 8 <= end-start <= 1024*1024:
        raise ValueError(f"Missing bounded string metadata {name}")
    raw = BytesIO()
    model.copy_bytes(raw, start, end-start)
    data = raw.getvalue()
    if struct.unpack_from("<Q", data)[0] != len(data)-8:
        raise ValueError("Invalid string extent")
    return data[8:].decode("utf-8")


def _write(model, output, directory, architecture, extra):
    ranges = model.metadata_value_ranges()
    metadata = {"general.architecture": architecture, **extra}
    with _output_model(output) as handle:
        count = len(ranges) + len(metadata.keys() - ranges.keys())
        handle.write(struct.pack("<4sIQQ", b"GGUF", 3, len(directory), count))
        for name, (kind, start, end) in ranges.items():
            handle.write(_string(name))
            if name in metadata:
                handle.write(struct.pack("<I", 8) + _string(metadata.pop(name)))
            else:
                handle.write(struct.pack("<I", kind))
                model.copy_bytes(handle, start, end-start)
        for name, value in metadata.items():
            handle.write(_string(name) + struct.pack("<I", 8) + _string(value))
        position = 0
        entries = []
        for tensor, dimensions, size, copy in directory:
            position = _align(position, model.alignment)
            entries.append((position, copy))
            handle.write(_string(tensor["name"]))
            handle.write(struct.pack(f"<I{len(dimensions)}QIQ", len(dimensions), *dimensions, tensor["type_id"], position))
            position += size
        data_start = _align(handle.tell(), model.alignment)
        if data_start + position > MAX_MODEL_BYTES:
            raise ValueError("Path model exceeds 16 GiB")
        for offset, copy in entries:
            handle.seek(data_start + offset)
            copy(handle)
        handle.truncate(data_start + position)


def _source_config(model):
    if (model.version != 3 or model._meta_scalar("general.architecture") != "qwen2moe" or
            any(k.startswith(("split.", PREFIX)) for k in model.metadata_value_ranges()) or not model.validate()["complete"]):
        raise ValueError("Expected a complete single original Qwen2MoE GGUF v3")
    config = tuple(model._meta_scalar("qwen2moe."+key) for key in ("block_count", "expert_count", "expert_used_count"))
    layers, count, used = config
    if (not all(type(v) is int for v in config) or not 1 <= layers <= 256 or not 1 <= used <= min(count, 64) or count > 1024):
        raise ValueError("Unsupported Qwen2MoE expert configuration")
    return config


def _initial_pool(model, initial, config):
    layers, count, used = config
    if initial is None: return [set() for _ in range(layers)], []
    with GGUF(initial) as candidate:
        if (candidate._meta_scalar("general.architecture") != ARCH or _text(candidate, PREFIX+"schema") != "1" or
                _text(candidate, PREFIX+"runtime") != "compact" or not candidate.validate()["complete"] or
                candidate.tokenizer_fingerprint() != model.tokenizer_fingerprint() or
                tuple(candidate._meta_scalar("qwen2moe."+k) for k in ("block_count", "expert_count", "expert_used_count")) != config):
            raise ValueError("Initial candidate must be a compatible complete compact path model")
        ids = json.loads(_text(candidate, PREFIX+"experts"))
        runs = json.loads(_text(candidate, PREFIX+"source_runs"))
        if (not isinstance(ids, list) or len(ids) != layers or
                any(not isinstance(row, list) or not used <= len(row) <= count or
                    any(type(i) is not int or not 0 <= i < count for i in row) or row != sorted(set(row)) for row in ids) or
                not isinstance(runs, list) or len(runs) > 1024 or
                any(not isinstance(r, str) or not re.fullmatch(r"[a-f0-9]{32}", r) for r in runs)):
            raise ValueError("Invalid initial expert pool or source runs")
        tensors = _all_tensors(model)
        if candidate.tensor_count != len(tensors): raise ValueError("Initial scaffold differs from source")
        for tensor in tensors:
            other = candidate.tensor(tensor["name"])
            match = EXPERT.fullmatch(tensor["name"])
            if match and (not 0 <= int(match[1]) < layers or len(tensor["dimensions"]) != 3 or tensor["dimensions"][2] != count):
                raise ValueError("Unexpected original expert layout")
            shape = [*tensor["dimensions"][:2], len(ids[int(match[1])])] if match else tensor["dimensions"]
            if other["dimensions"] != shape or other["type_id"] != tensor["type_id"]:
                raise ValueError("Initial tensor shapes/types differ from source")
    # Only IDs are retained. Export still copies all weights from the supplied original.
    return [set(row) for row in ids], runs


def _extra(selected, runs, runtime_only=False):
    if len(runs) > 1024: raise ValueError("Source-run inventory exceeds 1024 entries")
    result = {PREFIX+"schema": "1", PREFIX+"experts": json.dumps(selected, separators=(",", ":")),
              PREFIX+"source_runs": json.dumps(runs), PREFIX+"runtime": "guarded-v1" if runtime_only else "compact",
              PREFIX+"original_architecture": "qwen2moe"}
    if len(result[PREFIX+"experts"].encode())+8 > 1024*1024: raise ValueError("Expert map exceeds its metadata limit")
    return result


def _collect(trace, model_path, layers, count, used, allow_adapters=False):
    events = iter_events(trace, max_scan_bytes=1024**3)
    run = next(events, {})
    sources = run.get("source_files", [])
    if (run.get("event") != "run" or len(sources) != 1 or
            Path(sources[0]["path"]).resolve() != model_path or sources[0].get("stat") != source_stat(model_path)):
        raise ValueError("Every trace must identify the unchanged source model")
    if run.get("adapter_files") and not allow_adapters:
        raise ValueError("Export base paths from unadapted teacher-forced traces and retain correction adapters in the candidate manifest")
    for adapter in run.get("adapter_files", []):
        path = Path(adapter["path"])
        if source_stat(path) != adapter.get("stat") or path.stat().st_size != adapter.get("size_bytes"):
            raise ValueError("Adapter changed since routing collection")
    selected = [set() for _ in range(layers)]
    epochs, summary, prefill = {}, None, False
    for index, row in enumerate(events, start=1):
        if row.get("event") == "debug_edit":
            raise ValueError("Collect unmodified routing traces for a path model")
        if row.get("event") == "summary":
            summary = row
        match = TOPK.fullmatch(row.get("name", ""))
        if row.get("event") != "tensor" or not match:
            continue
        layer = int(match[1])
        shape = row.get("shape", [])
        if (row.get("run_id") != run.get("run_id") or not 0 <= layer < layers or
                row.get("phase") not in ("prefill", "decode") or row.get("dtype") != "i32" or
                len(shape) != 4 or shape[0] != used or shape[2:] != [1, 1] or not 1 <= shape[1] <= 64 or
                row.get("capture_partial") or row.get("capture_layout") != "ggml_logical_axis_0_fastest"):
            raise ValueError("Routing IDs must be complete native I32 single-sequence batches")
        total = shape[0] * shape[1]
        payload = _read_activation(trace, index, row, run.get("tensor_data_byte_order"), 0, total)
        if payload["count"] != total or payload["saved_elements"] != total:
            raise ValueError("Incomplete routing payload")
        ids = payload["values"]
        if (any(not 0 <= expert < count for expert in ids) or
                any(len(set(ids[i:i+used])) != used for i in range(0, len(ids), used))):
            raise ValueError("Expert ID outside original matrices or duplicate routing slot")
        selected[layer].update(ids)
        epochs.setdefault(row.get("graph_epoch"), set()).add(layer)
        prefill |= row["phase"] == "prefill"
    if (not summary or summary.get("status") != "completed" or summary.get("requests_skipped_by_event_cap") != 0 or
            not prefill or not epochs or any(blocks != set(range(layers)) for blocks in epochs.values())):
        raise ValueError("A complete prefill trace with routing from every block and epoch is required")
    return selected, run["run_id"]


def export_path_model(traces, model_path, output, runtime_only=False, initial=None):
    if not 1 <= len(traces) <= 64:
        raise ValueError("Use one to 64 complete routing traces")
    model_path = Path(model_path).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    with GGUF(model_path) as model:
        config = _source_config(model)
        layers, count, used = config
        selected, runs = _initial_pool(model, initial, config)
        for trace in traces:
            found, run = _collect(Path(trace).expanduser().resolve(strict=True), model_path, layers, count, used)
            for current, other in zip(selected, found):
                current.update(other)
            if run not in runs: runs.append(run)
        selected = [sorted(ids) for ids in selected]
        directory, expert_tensors = [], set()
        selected_bytes = support_bytes = 0
        for tensor in _all_tensors(model):
            match = EXPERT.fullmatch(tensor["name"])
            dimensions, size = tensor["dimensions"], tensor["nbytes"]
            if match:
                block = int(match[1])
                if not 0 <= block < layers or len(dimensions) != 3 or dimensions[2] != count or size % count:
                    raise ValueError("Unexpected expert tensor layout")
                expert_tensors.add((block, match[2]))
                ids, matrix_bytes = selected[block], size // count
                copied_bytes = len(ids)*matrix_bytes
                def copy(handle, tensor=tensor, ids=ids, matrix_bytes=matrix_bytes):
                    start = handle.tell()
                    for expert in ids:
                        if runtime_only: handle.seek(start+expert*matrix_bytes)
                        model.copy_bytes(handle, tensor["file_offset"] + expert*matrix_bytes, matrix_bytes)
                if not runtime_only:
                    dimensions = [*dimensions[:2], len(ids)]
                    size = copied_bytes
                selected_bytes += copied_bytes
            else:
                def copy(handle, tensor=tensor):
                    model.copy_bytes(handle, tensor["file_offset"], tensor["nbytes"])
                support_bytes += size
            directory.append((tensor, dimensions, size, copy))
        if expert_tensors != {(b, part) for b in range(layers) for part in ("gate", "up", "down")}:
            raise ValueError("Every block must have separate gate, up and down expert tensors")
        extra = _extra(selected, runs, runtime_only)
        if not runtime_only:
            from .coverage import _file_bytes
            required = _file_bytes(model, _all_tensors(model), selected, runs)
            available = shutil.disk_usage(output.parent).free
            if available < required+64*1024*1024:
                raise OSError(f"Not enough free space for compact export: {required} bytes plus 64 MiB reserve required; {available} available")
        _write(model, output, directory, "qwen2moe" if runtime_only else ARCH, extra)
        tokenizer = model.tokenizer_fingerprint()
        source_bytes = model.size_bytes
    with GGUF(output) as packed:
        if packed.tokenizer_fingerprint() != tokenizer:
            raise RuntimeError("Tokenizer changed during path export")
    return {"output": str(output), "bytes": output.stat().st_size, "source_bytes": source_bytes,
            "source_runs": runs, "expert_ids": selected, "selected_expert_bytes": selected_bytes,
            "scaffold_bytes": support_bytes, "tokenizer_sha256": tokenizer,
            "runtime_only": runtime_only,
            "scope": "observed expert union with full model scaffold; runtime route coverage required"}


def materialize_path_model(source, output):
    output = Path(output).expanduser().absolute()
    with GGUF(source) as model:
        if model._meta_scalar("general.architecture") != ARCH or _text(model, PREFIX+"schema") != "1":
            raise ValueError("Expected a compact Qwen2MoE path model")
        if _text(model, PREFIX+"runtime") != "compact" or not model.validate()["complete"]:
            raise ValueError("Invalid compact path model")
        layers, count, used = (model._meta_scalar("qwen2moe."+key) for key in ("block_count", "expert_count", "expert_used_count"))
        selected = json.loads(_text(model, PREFIX+"experts"))
        if (not isinstance(selected, list) or not isinstance(layers, int) or isinstance(layers, bool) or
                not 1 <= layers <= 256 or len(selected) != layers or not isinstance(count, int) or isinstance(count, bool) or
                not 1 <= count <= 1024 or not isinstance(used, int) or isinstance(used, bool) or not 1 <= used <= min(count, 64)):
            raise ValueError("Invalid expert map")
        for ids in selected:
            if (not isinstance(ids, list) or not used <= len(ids) <= count or
                    any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < count for i in ids) or
                    ids != sorted(set(ids))):
                raise ValueError("Invalid per-block expert IDs")
        directory, found = [], set()
        for tensor in _all_tensors(model):
            dimensions, size = tensor["dimensions"], tensor["nbytes"]
            match = EXPERT.fullmatch(tensor["name"])
            if match:
                block = int(match[1])
                if not 0 <= block < layers or len(dimensions) != 3 or dimensions[2] != len(selected[block]) or size % dimensions[2]:
                    raise ValueError("Compact tensor does not match its expert map")
                found.add((block, match[2]))
                ids, matrix_bytes = selected[block], size // dimensions[2]
                def copy(handle, tensor=tensor, ids=ids, matrix_bytes=matrix_bytes):
                    base = handle.tell()
                    for local, original in enumerate(ids):
                        handle.seek(base + original*matrix_bytes)
                        model.copy_bytes(handle, tensor["file_offset"] + local*matrix_bytes, matrix_bytes)
                dimensions = [*dimensions[:2], count]
                size = matrix_bytes*count
            else:
                def copy(handle, tensor=tensor):
                    model.copy_bytes(handle, tensor["file_offset"], tensor["nbytes"])
            directory.append((tensor, dimensions, size, copy))
        if found != {(b, part) for b in range(layers) for part in ("gate", "up", "down")}:
            raise ValueError("Incomplete compact FFN scaffold")
        _write(model, output, directory, "qwen2moe", {PREFIX+"runtime": "guarded-v1"})
        tokenizer = model.tokenizer_fingerprint()
    info = output.stat()
    with GGUF(output) as expanded:
        if expanded.tokenizer_fingerprint() != tokenizer:
            raise RuntimeError("Tokenizer changed during materialization")
    return {"output": str(output), "logical_bytes": info.st_size, "allocated_bytes": info.st_blocks*512,
            "requires_runtime": "gguf-trace with active route guard", "expert_ids": selected,
            "note": "Sparse storage adapter to the original tensor shapes; no RAM or speed reduction is claimed"}
