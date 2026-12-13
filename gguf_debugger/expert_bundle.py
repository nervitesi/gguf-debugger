"""Export one observed expert operation, its exact input, and its reference output."""
from __future__ import annotations

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model
from .routing import _map_selection
from .traces import iter_events

MAX_BUNDLE_BYTES = 64 * 1024 * 1024


def _string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_bundle(output, metadata, tensors, limit):
    offsets = []
    position = 0
    for _, _, _, size, _ in tensors:
        position = (position + 31) // 32 * 32
        offsets.append(position)
        position += size
    if position > limit:
        raise ValueError("Expert bundle payload exceeds its byte limit")
    with _output_model(output) as handle:
        handle.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
        for key, value in metadata.items():
            handle.write(_string(key) + struct.pack("<I", 8) + _string(value))
        for (name, shape, dtype, _, _), offset in zip(tensors, offsets):
            handle.write(_string(name))
            handle.write(struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, dtype, offset))
        handle.write(bytes((-handle.tell()) % 32))
        start = handle.tell()
        for (_, _, _, size, copy), offset in zip(tensors, offsets):
            handle.write(bytes(start + offset - handle.tell()))
            copy(handle)
            if handle.tell() != start + offset + size:
                raise RuntimeError("Wrong tensor byte count")
        if handle.tell() > limit:
            raise ValueError("Expert bundle exceeds its byte limit")


def _activation(sidecar, event, shape):
    count = shape[0] * shape[1] * shape[2] * shape[3]
    if (event.get("dtype") != "f32" or event.get("shape") != shape or event.get("capture_partial")
            or event.get("capture_layout") != "ggml_logical_axis_0_fastest"
            or event.get("data_file") != sidecar.name or event.get("captured_bytes") != count * 4):
        raise ValueError("A complete persisted F32 operand in logical order is required")
    offset = event.get("data_offset_bytes")
    if not isinstance(offset, int) or offset < 0 or count * 4 > MAX_BUNDLE_BYTES:
        raise ValueError("Invalid activation byte range")
    with sidecar.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(count * 4)
    if len(data) != count * 4:
        raise ValueError("Truncated activation sidecar")
    return data


def write_expert_bundle(trace_path, model_path, output, trace_index, substitute=None):
    trace = Path(trace_path).expanduser().resolve(strict=True)
    model_path = Path(model_path).expanduser().resolve(strict=True)
    sidecar = Path(f"{trace}.data.bin")
    if sidecar.is_symlink():
        raise ValueError("Tensor sidecar symlinks are unsupported")
    events = iter_events(trace, max_scan_bytes=1024 * 1024 * 1024)
    run = next(events, {})
    sources = run.get("source_files", [])
    if (run.get("event") != "run" or run.get("tensor_data_byte_order") != "little" or len(sources) != 1
            or Path(sources[0]["path"]).resolve() != model_path or sources[0].get("stat") != source_stat(model_path)):
        raise ValueError("Expected an unchanged single model from a little-endian native trace")

    by_id = {}
    operation = None
    epoch = None
    for index, event in enumerate(events, start=1):
        if event.get("event") == "tensor" and event.get("run_id") == run["run_id"]:
            if event["graph_epoch"] != epoch:
                by_id.clear()
                epoch = event["graph_epoch"]
            by_id[event["tensor_id"]] = (index, event)
        if index == trace_index:
            operation = event
            break
    if (not operation or operation.get("op") != "MUL_MAT_ID" or operation.get("phase") not in ("prefill","decode")
            or operation.get("run_id") != run.get("run_id")):
        raise ValueError("Select a single-row prefill/decode MUL_MAT_ID trace index")

    inputs = {item["source_index"]: item for item in operation["sources"]}
    with GGUF(model_path) as model:
        mapped = _map_selection(model, trace, run, inputs, by_id, 256)
        if mapped.get("omission_reason") or mapped.get("capture_partial") or mapped.get("routing_row_count") != 1:
            raise ValueError(f"Expected a complete direct expert route for one token: {mapped.get('omission_reason')}")
        ids = [slot["expert_id"] for slot in mapped["slots"]]
        if not ids or any(slot["status"] != "selected" for slot in mapped["slots"]):
            raise ValueError("Every captured slot must select a stored expert matrix")
        weight = model.tensor(mapped["weight_tensor"])
        effective = ids
        if substitute is not None:
            before, after = substitute
            if before not in ids or after in ids or not 0 <= after < mapped["expert_count"]:
                raise ValueError("Substitution requires a selected expert and a different, unselected expert from the same tensor")
            effective = [after if expert == before else expert for expert in ids]
        remap = {expert: local for local, expert in enumerate(dict.fromkeys(effective))}
        matrix_bytes = weight["nbytes"] // mapped["expert_count"]
        if 2 * 1024 * 1024 + len(remap) * matrix_bytes > MAX_BUNDLE_BYTES:
            raise ValueError("Expert bundle exceeds its 64 MiB limit")
        activation = by_id.get(inputs[1]["tensor_id"])
        if not activation:
            raise ValueError("Capture the activation producer in the same run and graph epoch")
        in_shape = inputs[1]["shape"]
        out_shape = operation["shape"]
        packed = _activation(sidecar, activation[1], in_shape)
        reference = _activation(sidecar, operation, out_shape)
        local_ids = struct.pack(f"<{len(ids)}i", *(remap[expert] for expert in effective))
        def copy_experts(handle):
            for expert in remap:
                model.copy_bytes(handle, weight["file_offset"] + expert * matrix_bytes, matrix_bytes)

        tensors = [("experts", [*weight["dimensions"][:2], len(remap)], weight["type_id"],
                    len(remap) * matrix_bytes, copy_experts)]
        for name, shape, dtype, raw in (
            ("activation", in_shape, 0, packed),
            ("routing_ids", [len(ids), 1], 26, local_ids),
            ("reference", out_shape, 0, reference),
        ):
            tensors.append((name, shape, dtype, len(raw), lambda handle, raw=raw: handle.write(raw)))
        metadata = {
            "general.name": "Observed MoE expert operation",
            "expert_replay.source_run": run["run_id"],
            "expert_replay.tensor": mapped["weight_tensor"],
            "expert_replay.expert_ids": json.dumps(list(remap)),
            "expert_replay.slot_ids": json.dumps(ids),
            "expert_replay.executed_slot_ids": json.dumps(effective),
            "expert_replay.epoch": str(epoch),
            "expert_replay.trace_index": str(trace_index),
            "expert_replay.phase": operation["phase"],
        }
        _write_bundle(output, metadata, tensors, MAX_BUNDLE_BYTES)
    return {"output": str(output), "trace_index": trace_index, "operation": operation["name"],
            "expert_ids": ids, "executed_expert_ids": effective,
            "source_tensor": mapped["weight_tensor"], "activation_trace_index": activation[0]}


def write_expert_step(trace, model, output, epoch):
    events = iter_events(trace, max_scan_bytes=1024 * 1024 * 1024)
    run = next(events, {})
    indexes = []
    summary = {}
    for index, row in enumerate(events, start=1):
        if row.get("event") == "summary":
            summary = row
        if (row.get("run_id") == run.get("run_id") and row.get("graph_epoch") == epoch
                and row.get("phase") == "decode" and row.get("op") == "MUL_MAT_ID"):
            indexes.append(index)
    if (not 1 <= len(indexes) <= 256 or run.get("filters") != ["ffn_"]
            or summary.get("status") != "completed" or summary.get("requests_skipped_by_event_cap") != 0):
        raise ValueError("Expected a complete decode epoch with the ffn_ filter and up to 256 routed operations")
    entries = []
    tensors = []
    with TemporaryDirectory(prefix=".expert-step-", dir=Path(output).expanduser().absolute().parent) as directory:
        for index in indexes:
            part = Path(directory) / f"{index}.gguf"
            entries.append(write_expert_bundle(trace, model, part, index))
            with GGUF(part) as component:
                for tensor in component.tensors()["items"]:
                    def copy(handle, source=part, tensor=tensor):
                        with GGUF(source) as saved:
                            saved.copy_bytes(handle, tensor["file_offset"], tensor["nbytes"])
                    tensors.append((f"op.{index}.{tensor['name']}", tensor["dimensions"],
                                    tensor["type_id"], tensor["nbytes"], copy))
        # The parts are temporary. Store only the trace identities in the output.
        for entry in entries:
            del entry["output"]
        metadata = {"general.name": "Observed MoE decode operations",
                    "expert_replay.source_run": run["run_id"], "expert_replay.epoch": str(epoch),
                    "expert_replay.operations": json.dumps(entries, separators=(",", ":"))}
        _write_bundle(output, metadata, tensors, 2 * 1024 * 1024 * 1024)
    return {"output": str(output), "epoch": epoch, "operations": entries}
