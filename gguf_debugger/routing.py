"""Map observed, verified MoE operation inputs to stored expert matrices."""
from __future__ import annotations

from pathlib import Path
import json
import re

from .reader import GGUF
from .traces import _read_activation, event_kind, iter_events


EXPERT_WEIGHT = re.compile(r"blk\.\d+\.ffn_(?:gate_up|gate|up|down)_exps\.weight")
EXPERT_IDS = re.compile(r"(?:ffn_moe_topk|path_local_ids)-\d+")


def moe_routing(trace_path: str | Path, model_path: str | Path, offset: int = 0,
                limit: int = 20, max_ids: int = 64) -> dict:
    """Read selected IDs from the captured input edge, not an activation score."""
    if not 0 <= offset <= 1_000_000 or not 1 <= limit <= 200 or not 1 <= max_ids <= 256:
        raise ValueError("offset must be 0..1000000, limit 1..200 and max_ids 1..256")
    rows = []
    seen = 0
    has_more = False
    captured_ids = {}
    model_path = Path(model_path).expanduser().resolve()
    with GGUF(model_path) as model:
        inspected = model.inspect()
        if (inspected["split"]["split.count"] or 1) != 1:
            raise ValueError("MoE mapping currently requires a single GGUF")
        events = iter_events(trace_path)
        run = next(events, None)
        if not run or event_kind(run) != "run" or not run.get("run_id"):
            raise ValueError("A native trace with run_id is required")
        if (Path(run.get("source_file", "")).resolve() != model_path or
                run.get("source_file_size_bytes") != model.size_bytes):
            raise ValueError("The model path and size must match the trace run")
        run_id = run["run_id"]
        epoch = None
        for index, event in enumerate(events, start=1):
            if event_kind(event) != "tensor" or event.get("run_id") != run_id:
                continue
            if event.get("graph_epoch") != epoch:
                epoch = event.get("graph_epoch")
                captured_ids.clear()
            if event.get("dtype") == "i32" and EXPERT_IDS.fullmatch(event.get("name", "")):
                captured_ids[event["tensor_id"]] = (index, event)
            if event.get("op") != "MUL_MAT_ID":
                continue
            seen += 1
            if seen <= offset:
                continue
            if len(rows) == limit:
                has_more = True
                break
            sources = {source["source_index"]: source for source in event["sources"]}
            row = {"trace_index": index, "run_id": run_id, "graph_epoch": epoch,
                   "tensor_id": event["tensor_id"], "name": event["name"]}
            row.update(_map_selection(model, trace_path, run, sources, captured_ids, max_ids))
            rows.append(row)
    return {"items": rows, "offset": offset, "limit": limit, "has_more": has_more,
            "scope": "Observed MUL_MAT_ID nodes and captured routing IDs only",
            "model_match": "recorded source path and file size"}


def _map_selection(model, trace_path, run, sources, captured_ids, max_ids):
    weights, ids = sources.get(0, {}), sources.get(2, {})
    weight_name = weights.get("name", "")
    if not EXPERT_WEIGHT.fullmatch(weight_name) or not EXPERT_IDS.fullmatch(ids.get("name", "")):
        return {"omission_reason": "expert_weight_or_routing_edge_unrecognized"}
    try:
        entry = model.tensor(weight_name)
    except ValueError:
        return {"omission_reason": "weight_tensor_absent_from_gguf"}
    dimensions = entry["dimensions"]
    compact = model._meta_scalar("general.architecture") == "qwen2moe_path"
    local = ids.get("name", "").startswith("path_local_ids-")
    if compact != local or compact != bool(run.get("compact_path_execution")):
        return {"omission_reason": "expert_id_space_does_not_match_model"}
    original_ids = None
    if compact:
        # Delayed import avoids the exporter -> routing -> path-model cycle.
        from .path_model import _text
        try:
            block = int(weight_name.split(".")[1])
            original_ids = json.loads(_text(model, "debugger.path.experts"))[block]
            if (len(original_ids) != dimensions[2] or any(type(v) is not int for v in original_ids) or
                    original_ids != sorted(set(original_ids))):
                raise ValueError("Invalid compact expert map")
        except (ValueError, IndexError, KeyError, TypeError):
            return {"omission_reason": "compact_expert_map_unverified"}
    shape = ids.get("shape", [])
    if (len(dimensions) != 3 or weights.get("shape") != [*dimensions, 1] or not entry["nbytes"]
            or str(weights.get("dtype", "")).casefold() != entry["type"].casefold()
            or entry["file_offset"] + entry["nbytes"] > model.size_bytes
            or ids.get("dtype") != "i32" or len(shape) != 4 or shape[2:] != [1, 1]
            or shape[0] <= 0 or shape[1] <= 0):
        return {"omission_reason": "expert_weight_or_routing_shape_unverified"}
    observed = captured_ids.get(ids.get("tensor_id"))
    if not observed or not observed[1].get("data_file"):
        return {"omission_reason": "routing_ids_not_persisted"}
    index, event = observed
    if event.get("shape") != shape or event.get("capture_layout") != "ggml_logical_axis_0_fastest":
        return {"omission_reason": "routing_payload_layout_unverified"}
    total_ids = shape[0] * shape[1]
    payload = _read_activation(trace_path, index, event, run.get("tensor_data_byte_order"), 0, min(max_ids, total_ids))
    experts = dimensions[2]
    matrix_bytes = entry["nbytes"] // experts
    selected = []
    for ordinal, expert_id in enumerate(payload["values"]):
        slot = {"row": ordinal // shape[0], "slot": ordinal % shape[0], "expert_id": expert_id}
        if expert_id == -1:
            slot["status"] = "unselected"
        elif not 0 <= expert_id < experts:
            slot["status"] = "out_of_range"
        else:
            slot.update(status="selected", file_offset=entry["file_offset"] + expert_id * matrix_bytes,
                        byte_count=matrix_bytes)
            if compact: slot.update(local_expert_id=expert_id, original_expert_id=original_ids[expert_id])
        selected.append(slot)
    return {
        "weight_tensor": weight_name, "expert_axis": 2, "expert_count": experts,
        "expert_id_space": "compact_local" if compact else "original",
        "routing_trace_index": index, "routing_tensor_id": ids["tensor_id"],
        "routing_row_count": shape[1], "slots_per_row": shape[0],
        "capture_partial": len(selected) < total_ids,
        "slots": selected, "omission_reason": None,
    }
