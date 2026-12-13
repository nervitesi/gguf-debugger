"""Read-only accounting of observed routes, storage cost and marginal coverage."""
from __future__ import annotations

from pathlib import Path

from .expert_bundle import _string
from .path_model import (ARCH, EXPERT, MAX_MODEL_BYTES, _all_tensors, _collect,
                         _extra, _initial_pool, _source_config)
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _align
from .traces import iter_events


def _file_bytes(model, tensors, selected, runs):
    """Count the actual exporter header/alignment, without reading weight payloads."""
    overrides = {"general.architecture": ARCH, **_extra([sorted(ids) for ids in selected], runs)}
    header = 24
    for name, (_, start, end) in model.metadata_value_ranges().items():
        header += len(_string(name))+4
        header += len(_string(overrides.pop(name))) if name in overrides else end-start
    header += sum(len(_string(name))+4+len(_string(value)) for name, value in overrides.items())
    payload = 0
    for tensor in tensors:
        header += len(_string(tensor["name"]))+4+8*len(tensor["dimensions"])+4+8
        size = tensor["nbytes"]
        match = EXPERT.fullmatch(tensor["name"])
        if match: size = size//tensor["dimensions"][2]*len(selected[int(match[1])])
        payload = _align(payload, model.alignment)+size
    total = _align(header, model.alignment)+payload
    if total > MAX_MODEL_BYTES: raise ValueError("Planned compact model exceeds 16 GiB")
    return total


def plan_path_model(traces, model_path, initial=None):
    if not 1 <= len(traces) <= 64: raise ValueError("Plan from one to 64 complete routing traces")
    paths = [Path(path).expanduser().resolve(strict=True) for path in traces]
    if len(set(paths)) != len(paths): raise ValueError("Duplicate traces would distort marginal coverage")
    model_path = Path(model_path).expanduser().resolve(strict=True)
    original_stat = source_stat(model_path)
    with GGUF(model_path) as model:
        config = _source_config(model)
        layers, count, used = config
        tensors = _all_tensors(model)
        per_expert, support, found = [0]*layers, 0, set()
        for tensor in tensors:
            match = EXPERT.fullmatch(tensor["name"])
            if not match:
                support += tensor["nbytes"]; continue
            block = int(match[1]); dims = tensor["dimensions"]
            if not 0 <= block < layers or len(dims) != 3 or dims[2] != count or tensor["nbytes"] % count:
                raise ValueError("Unexpected original expert tensor layout")
            found.add((block, match[2])); per_expert[block] += tensor["nbytes"]//count
        if found != {(b, part) for b in range(layers) for part in ("gate", "up", "down")}:
            raise ValueError("Every block needs separate gate/up/down experts")
        selected, runs = _initial_pool(model, initial, config)
        initial_ids = [set(row) for row in selected]
        initial_bytes = sum(len(row)*cost for row, cost in zip(selected, per_expert))
        steps, adapted = [], []
        for path in paths:
            run = next(iter_events(path))
            ids, run_id = _collect(path, model_path, *config, allow_adapters=True)
            if run_id in {step["run_id"] for step in steps}: raise ValueError("Duplicate run IDs in route plan")
            additions = [row-pool for row, pool in zip(ids, selected)]
            missing = [row-pool for row, pool in zip(ids, initial_ids)]
            added_bytes = sum(len(row)*cost for row, cost in zip(additions, per_expert))
            for pool, row in zip(selected, ids): pool.update(row)
            if run_id not in runs: runs.append(run_id)
            if run.get("adapter_files"): adapted.append(run_id)
            steps.append({"trace": str(path), "run_id": run_id, "gpu_layers": run.get("gpu_layers_requested"),
                          "sampling": run.get("sampling"), "prompt_tokens": run.get("prompt_token_count"),
                          "replay_tokens": len(run.get("replay_token_ids", [])),
                          "covered_by_initial": not any(missing), "new_experts": sum(map(len, additions)),
                          "added_expert_bytes": added_bytes,
                          "cumulative_expert_bytes": sum(len(row)*cost for row, cost in zip(selected, per_expert)),
                          "planned_file_bytes": _file_bytes(model, tensors, selected, runs)})
        if source_stat(model_path) != original_stat: raise ValueError("Source changed during route planning")
        expert_bytes = sum(len(row)*cost for row, cost in zip(selected, per_expert))
        return {"source_model": str(model_path), "source_stat": original_stat, "source_bytes": model.size_bytes,
                "initial": str(Path(initial).resolve()) if initial is not None else None,
                "initial_expert_bytes": initial_bytes, "selected_expert_bytes": expert_bytes,
                "additional_expert_bytes": expert_bytes-initial_bytes, "scaffold_bytes": support,
                "source_expert_bytes": sum(per_expert)*count, "planned_file_bytes": steps[-1]["planned_file_bytes"],
                "source_runs": runs, "steps": steps, "adapted_trace_runs": adapted,
                "directly_exportable_traces": not adapted, "response_correctness_evaluated": False,
                "blocks": [{"block": block, "selected_ids": sorted(ids), "added_ids": sorted(ids-initial_ids[block]),
                            "bytes_per_expert": per_expert[block]} for block, ids in enumerate(selected)],
                "scope": "observed route/storage accounting only; no response, latency or RAM prediction; adapted traces need separate correction inventory and unadapted export captures"}
