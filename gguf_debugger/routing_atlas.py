"""Bounded routing analysis over recorded traces, plus capture budgets.

The trace functions read router tensors that the native collector already
saved (``ffn_moe_logits``, ``ffn_moe_probs``, ``ffn_moe_topk`` and
``ffn_moe_weights``). They never execute a model. A recorded value describes
the observed run: each new capture configuration needs its own transparency
control against an unobserved (``no_trace``) run before it is read as a
property of that run.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import random
import re
from typing import Any

from .reader import GGUF
from .traces import DEFAULT_SCAN_BYTES, _read_activation, event_kind, iter_events

ROUTER_NODE = re.compile(r"(ffn_moe_logits|ffn_moe_probs|ffn_moe_topk|ffn_moe_weights)-(\d+)")
LAYOUT = "ggml_logical_axis_0_fastest"
DEFAULT_THRESHOLDS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
SORTS = ("position", "layer", "margin")
MAX_LAYER = 4095
MAX_EXPERTS = 4096
MAX_GROUP_ROWS = 8192
MAX_TRACES = 512
MAX_CURVE_POINTS = 200

NOTES = [
    "logit_margin = weakest selected logit - best unselected logit: a change of the "
    "router scores larger than this gap can swap one selected expert.",
    "Only rows that the graph computed are present; the last block of a prefill usually "
    "computes the output row only.",
    "A trace describes the observed run. Validate each capture configuration against a "
    "no_trace control before treating margins as properties of the unobserved model.",
    "position_inferred marks a single computed row assumed to be the batch's last token.",
]


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def _layer_filter(layers: Any) -> frozenset[int] | None:
    if layers is None:
        return None
    if not isinstance(layers, (list, tuple)) or not 1 <= len(layers) <= 256:
        raise ValueError("layers must list 1..256 block indexes")
    return frozenset(_integer(value, "layer", 0, MAX_LAYER) for value in layers)


def _thresholds(values: Any) -> tuple[float, ...]:
    if values is None:
        return DEFAULT_THRESHOLDS
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 16:
        raise ValueError("margin_thresholds must list 1..16 values")
    checked = []
    for value in values:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value <= 1000):
            raise ValueError("margin thresholds must be finite logit gaps in (0, 1000]")
        checked.append(float(value))
    return tuple(sorted(set(checked)))


def _finite(values: list[Any]) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in values)


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.7g}") if math.isfinite(value) else value
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return value


def _public(record: dict[str, Any]) -> dict[str, Any]:
    return _rounded({key: value for key, value in record.items() if not key.startswith("_")})


def _quantiles(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    count = len(ordered)

    def at(fraction: float) -> float:
        return ordered[min(count - 1, max(0, math.ceil(fraction * count) - 1))]

    return _rounded({"count": count, "min": ordered[0], "p10": at(.1), "p25": at(.25),
                     "median": at(.5), "p75": at(.75), "max": ordered[-1]})


def _threshold_key(value: float) -> str:
    return f"{value:g}"


def _softmax(scores: list[float]) -> list[float]:
    peak = max(scores)
    exps = [math.exp(score - peak) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
    keys = ("run_id", "source_file", "source_file_size_bytes", "backend_selection",
            "gpu_layers_requested", "threads", "batch_size", "ubatch_size", "ctx_size",
            "compact_path_execution", "tracing_enabled", "filters", "prompt_token_count",
            "n_predict")
    summary = {key: run.get(key) for key in keys if key in run}
    summary["adapter_count"] = len(run.get("adapter_files") or [])
    return summary


def _token_map(run: dict[str, Any], generated: dict[int, int]) -> tuple[dict[int, int], int]:
    tokens: dict[int, int] = {}
    prompt = run.get("prompt_token_ids")
    if isinstance(prompt, list):
        tokens.update((position, token) for position, token in enumerate(prompt)
                      if type(token) is int)
        replay = run.get("replay_token_ids")
        if isinstance(replay, list):
            tokens.update((len(prompt) + offset, token) for offset, token in enumerate(replay)
                          if type(token) is int)
    conflicts = 0
    for position, token in generated.items():
        if tokens.get(position, token) != token:
            conflicts += 1
        tokens[position] = token
    return tokens, conflicts


def _payload(path: Path, endian: Any, item: tuple[int, dict[str, Any]] | None, dtype: str,
             omissions: Counter) -> tuple[list[int], list[Any]] | None:
    if item is None:
        return None
    index, event = item
    shape = event.get("shape")
    if (event.get("dtype") != dtype or not isinstance(shape, list) or len(shape) != 4
            or not all(type(size) is int and size > 0 for size in shape)):
        omissions["unexpected_dtype_or_shape"] += 1
        return None
    if event.get("capture_layout") != LAYOUT:
        omissions["layout_unverified"] += 1
        return None
    captured = event.get("captured_bytes")
    elements = shape[0] * shape[1] * shape[2] * shape[3]
    if event.get("capture_partial", True) is not False or not event.get("data_file"):
        omissions["partial_or_unsaved_capture"] += 1
        return None
    # Logical captures pack strided VIEW rows. total_tensor_bytes describes
    # the physical source span, which can be much larger than this payload.
    if type(captured) is not int or captured != elements * 4:
        omissions["byte_count_mismatch"] += 1
        return None
    try:
        values = _read_activation(path, index, event, endian, 0, elements)["values"]
    except ValueError:
        omissions["payload_unreadable"] += 1
        return None
    if len(values) != elements:
        omissions["payload_truncated"] += 1
        return None
    return shape, values


def _analyze(score: list[Any] | None, prob: list[Any] | None, selected: list[Any] | None,
             weights: list[Any] | None, experts: int | None, k: int | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "experts": None, "weights": None, "selection_source": None, "logit_margin": None,
        "prob_margin": None, "runner_up": None, "order_gap": None, "order_descending": None,
        "selected_mass": None, "entropy_nats": None, "probabilities": None,
        "consistent_with_scores": None, "weights_match_probabilities": None,
        "weight_probability_max_abs_diff": None, "status": "ok",
    }
    if any(values is not None and not _finite(values) for values in (score, prob, weights)):
        result["status"] = "nonfinite"
        return result
    if selected is not None and (any(type(e) is not int for e in selected)
                                 or len(set(selected)) != len(selected)
                                 or (experts is not None and any(not 0 <= e < experts for e in selected))):
        result["status"] = "invalid_selection"
        return result
    probs = None
    if prob is not None:
        probs, result["probabilities"] = [float(p) for p in prob], "captured"
    elif score is not None:
        probs, result["probabilities"] = _softmax([float(s) for s in score]), "derived_float64"
    if probs is not None:
        result["entropy_nats"] = -sum(p * math.log(p) for p in probs if p > 0)
        result["_probs"] = probs
    if score is not None:
        result["_scores"] = [float(s) for s in score]
    if selected is not None:
        chosen, result["selection_source"] = list(selected), "captured_ids"
    elif k is not None and probs is not None:
        chosen = sorted(range(len(probs)), key=lambda e: (-probs[e], e))[:k]
        result["selection_source"] = "derived_from_scores"
    else:
        result["status"] = "selection_missing"
        return result
    result["experts"] = chosen
    if weights is not None:
        result["weights"] = [float(w) for w in weights]
    gaps = result.get("_scores")
    if gaps is None and probs is not None:
        gaps = [math.log(p) if p > 0 else -math.inf for p in probs]
    total = experts if experts is not None else (len(gaps) if gaps is not None else None)
    if gaps is not None and total is not None and len(chosen) < total:
        members = set(chosen)
        unselected = [e for e in range(total) if e not in members]
        runner = max(unselected, key=lambda e: (gaps[e], -e))
        margin = min(gaps[e] for e in chosen) - gaps[runner]
        if math.isfinite(margin):
            result.update(logit_margin=margin, consistent_with_scores=margin >= 0)
        result["runner_up"] = runner
        ordered = [gaps[e] for e in chosen]
        steps = [first - second for first, second in zip(ordered, ordered[1:])]
        if steps and _finite(steps):
            result.update(order_gap=min(steps), order_descending=all(step >= 0 for step in steps))
        if probs is not None:
            result["prob_margin"] = min(probs[e] for e in chosen) - max(probs[e] for e in unselected)
    if probs is not None:
        result["selected_mass"] = sum(probs[e] for e in chosen)
        if weights is not None and len(weights) == len(chosen):
            differences = [abs(float(w) - probs[e]) for w, e in zip(weights, chosen)]
            result["weight_probability_max_abs_diff"] = max(differences)
            if result["probabilities"] == "captured":
                result["weights_match_probabilities"] = all(d == 0 for d in differences)
    return result


def _group_rows(path: Path, endian: Any, key: tuple, nodes: dict[str, tuple[int, dict]],
                tokens: dict[int, int], pieces: dict[int, str], omissions: Counter) -> list[dict]:
    epoch, layer, start, end = key
    logits = _payload(path, endian, nodes.get("ffn_moe_logits"), "f32", omissions)
    probs = _payload(path, endian, nodes.get("ffn_moe_probs"), "f32", omissions)
    topk = _payload(path, endian, nodes.get("ffn_moe_topk"), "i32", omissions)
    weights = _payload(path, endian, nodes.get("ffn_moe_weights"), "f32", omissions)
    experts = rows = k = None
    if logits and probs and logits[0] != probs[0]:
        omissions["logit_probability_shape_mismatch"] += 1
        probs = None
    scores = logits or probs
    if scores:
        if scores[0][2:] != [1, 1]:
            omissions["score_shape_unverified"] += 1
            return []
        experts, rows = scores[0][0], scores[0][1]
    if topk:
        if topk[0][2:] != [1, 1] or (rows is not None and topk[0][1] != rows):
            omissions["selection_shape_unverified"] += 1
            topk = None
        else:
            k, rows = topk[0][0], topk[0][1]
    if weights:
        shape = weights[0]
        if (shape[0] != 1 or shape[3] != 1 or (k is not None and shape[1] != k)
                or (rows is not None and shape[2] != rows)):
            omissions["weight_shape_unverified"] += 1
            weights = None
        else:
            k, rows = shape[1], shape[2]
    if rows is None:
        return []
    if rows > MAX_GROUP_ROWS or (experts or 0) > MAX_EXPERTS:
        omissions["group_too_large"] += 1
        return []
    phase = next((event.get("phase") for _, event in nodes.values() if event.get("phase")), None)
    batch = end - start if type(start) is int and type(end) is int and end > start else None
    records = []
    for row in range(rows):
        position, inferred = None, False
        if batch is not None and rows == batch:
            position = start + row
        elif batch is not None and rows == 1:
            position, inferred = end - 1, True
        record = {"layer": layer, "graph_epoch": epoch, "phase": phase, "row": row,
                  "position": position, "position_inferred": inferred,
                  "token_id": tokens.get(position) if position is not None else None,
                  "_start": start, "_end": end, "_experts_total": experts}
        if position in pieces:
            record["piece"] = pieces[position]
        record.update(_analyze(
            logits[1][row * experts:(row + 1) * experts] if logits else None,
            probs[1][row * experts:(row + 1) * experts] if probs else None,
            topk[1][row * k:(row + 1) * k] if topk else None,
            weights[1][row * k:(row + 1) * k] if weights else None, experts, k))
        records.append(record)
    return records


def load_routing(path: str | Path, layers: frozenset[int] | None = None,
                 max_scan_bytes: int = DEFAULT_SCAN_BYTES) -> dict[str, Any]:
    """Parse every recorded router row of one native trace."""
    source = Path(path).resolve()
    events = iter_events(source, max_scan_bytes)
    run = next(events, None)
    if not run or event_kind(run) != "run" or not run.get("run_id"):
        raise ValueError("A native trace with run_id is required")
    run_id, endian = run["run_id"], run.get("tensor_data_byte_order")
    groups: dict[tuple, dict[str, tuple[int, dict]]] = {}
    generated: dict[int, int] = {}
    pieces: dict[int, str] = {}
    duplicates = 0
    for index, event in enumerate(events, start=1):
        kind = event_kind(event)
        if kind == "token" and type(event.get("position")) is int and type(event.get("token_id")) is int:
            generated[event["position"]] = event["token_id"]
            if isinstance(event.get("piece"), str):
                pieces[event["position"]] = event["piece"]
            continue
        if kind != "tensor" or event.get("run_id") != run_id:
            continue
        match = ROUTER_NODE.fullmatch(str(event.get("name", "")))
        if not match:
            continue
        layer = int(match.group(2))
        if layers is not None and layer not in layers:
            continue
        key = (event.get("graph_epoch"), layer, event.get("token_position_start"),
               event.get("token_position_end_exclusive"))
        slot = groups.setdefault(key, {})
        if match.group(1) in slot:
            duplicates += 1
            continue
        slot[match.group(1)] = (index, event)
    tokens, conflicts = _token_map(run, generated)
    omissions: Counter = Counter()
    rows: list[dict[str, Any]] = []
    order = sorted(groups, key=lambda key: tuple(-1 if part is None else part for part in key))
    for key in order:
        rows.extend(_group_rows(source, endian, key, groups[key], tokens, pieces, omissions))
    return {"path": str(source), "run": _run_summary(run), "rows": rows,
            "omissions": dict(omissions), "duplicate_router_events": duplicates,
            "tokens": tokens, "token_conflicts": conflicts,
            "scan_budget_may_truncate": source.stat().st_size > max_scan_bytes}


def _sorted_rows(rows: list[dict[str, Any]], sort: str) -> list[dict[str, Any]]:
    def place(row):
        return row["position"] if row["position"] is not None else row["_start"] or 0
    if sort == "margin":
        return sorted(rows, key=lambda r: (r["logit_margin"] is None,
                                           r["logit_margin"] if r["logit_margin"] is not None else 0,
                                           r["layer"], place(r), r["row"]))
    if sort == "layer":
        return sorted(rows, key=lambda r: (r["layer"], place(r), r["row"]))
    return sorted(rows, key=lambda r: (place(r), r["layer"], r["row"]))


def _page(offset: int, limit: int) -> None:
    _integer(offset, "offset", 0, 1_000_000)
    _integer(limit, "limit", 1, 200)


def routing_summary(path: str | Path, layers: list[int] | None = None, offset: int = 0,
                    limit: int = 20, sort: str = "position",
                    margin_thresholds: list[float] | None = None) -> dict[str, Any]:
    """Margins, entropy and consistency of every recorded router row, with a bounded page."""
    _page(offset, limit)
    if sort not in SORTS:
        raise ValueError(f"sort must be one of {', '.join(SORTS)}")
    thresholds = _thresholds(margin_thresholds)
    data = load_routing(path, _layer_filter(layers))
    rows = data["rows"]
    margins = [r["logit_margin"] for r in rows if r["logit_margin"] is not None]
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_layer.setdefault(row["layer"], []).append(row)
    layer_reports = []
    for layer in sorted(by_layer):
        items = by_layer[layer]
        layer_margins = [r["logit_margin"] for r in items if r["logit_margin"] is not None]
        used = Counter(e for r in items for e in (r["experts"] or []))
        layer_reports.append(_rounded({
            "layer": layer, "rows": len(items), "rows_with_margin": len(layer_margins),
            "logit_margin_min": min(layer_margins) if layer_margins else None,
            "logit_margin_median": (_quantiles(layer_margins) or {}).get("median"),
            "rows_below": {_threshold_key(t): sum(m < t for m in layer_margins) for t in thresholds},
            "distinct_experts": len(used),
            "most_selected": [[expert, count] for expert, count in used.most_common(4)],
            "inconsistent_rows": sum(r["consistent_with_scores"] is False for r in items),
        }))
    ordered = _sorted_rows(rows, sort)
    return {
        "path": data["path"], "run": data["run"], "rows_total": len(rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "logit_margin_quantiles": _quantiles(margins),
        "rows_below_logit_margin": {_threshold_key(t): sum(m < t for m in margins) for t in thresholds},
        "inconsistent_rows": sum(r["consistent_with_scores"] is False for r in rows),
        "weight_mismatch_rows": sum(r["weights_match_probabilities"] is False for r in rows),
        "layers": layer_reports,
        "items": [_public(r) for r in ordered[offset:offset + limit]],
        "offset": offset, "limit": limit, "sort": sort,
        "has_more": offset + limit < len(ordered),
        "omissions": data["omissions"], "duplicate_router_events": data["duplicate_router_events"],
        "token_conflicts": data["token_conflicts"],
        "scan_budget_may_truncate": data["scan_budget_may_truncate"],
        "notes": NOTES,
    }


def _first_divergence(first: dict[int, int], second: dict[int, int]) -> tuple[int | None, int]:
    shared = sorted(set(first) & set(second))
    for position in shared:
        if first[position] != second[position]:
            return position, shared.index(position)
    return None, len(shared)


def _margin_bins(thresholds: tuple[float, ...]) -> list[tuple[str, float, float]]:
    edges = (0.0,) + thresholds + (math.inf,)
    bins = [("< 0", -math.inf, 0.0)]
    bins += [(f"[{_threshold_key(low)}, {_threshold_key(high)})", low, high)
             for low, high in zip(edges, edges[1:])]
    return bins


def routing_compare(path: str | Path, other: str | Path, layers: list[int] | None = None,
                    offset: int = 0, limit: int = 20,
                    margin_thresholds: list[float] | None = None) -> dict[str, Any]:
    """Align two traces on the same token positions and relate routing changes to margins."""
    _page(offset, limit)
    thresholds = _thresholds(margin_thresholds)
    selected = _layer_filter(layers)
    first, second = load_routing(path, selected), load_routing(other, selected)
    divergence, compared = _first_divergence(first["tokens"], second["tokens"])

    def index(data):
        table, duplicates = {}, 0
        for row in data["rows"]:
            if row["experts"] is None:
                continue
            key = (row["layer"], row["_start"], row["_end"], row["row"])
            if key in table:
                duplicates += 1
                continue
            table[key] = row
        return table, duplicates

    left, left_duplicates = index(first)
    right, right_duplicates = index(second)
    categories: Counter = Counter()
    per_layer: dict[int, Counter] = {}
    bins = _margin_bins(thresholds)
    bin_rows, bin_flips = Counter(), Counter()
    flip_margins, unchanged_margins, drifts, changed = [], [], [], []
    explained = excluded = 0
    for key in sorted(set(left) & set(right), key=lambda k: tuple(-1 if v is None else v for v in k)):
        a, b = left[key], right[key]
        position = a["position"]
        if divergence is not None and ((position is not None and position >= divergence)
                                       or (position is None and (a["_end"] or 0) > divergence)):
            excluded += 1
            continue
        same_set = set(a["experts"]) == set(b["experts"])
        category = ("same_set_same_order" if a["experts"] == b["experts"]
                    else "same_set_other_order" if same_set else "different_set")
        categories[category] += 1
        per_layer.setdefault(a["layer"], Counter())[category] += 1
        drift = None
        scores_a, scores_b = a.get("_scores"), b.get("_scores")
        if scores_a is not None and scores_b is not None and len(scores_a) == len(scores_b):
            drift = max(abs(x - y) for x, y in zip(scores_a, scores_b))
            drifts.append(drift)
        margin = a["logit_margin"]
        if margin is not None:
            (unchanged_margins if same_set else flip_margins).append(margin)
            label = next(name for name, low, high in bins if low <= margin < high)
            bin_rows[label] += 1
            if not same_set:
                bin_flips[label] += 1
                if drift is not None and drift >= margin:
                    explained += 1
        if category != "same_set_same_order":
            changed.append(_rounded({
                "layer": a["layer"], "position": position, "token_id": a["token_id"],
                "row": a["row"], "change": category,
                "experts_a": a["experts"], "experts_b": b["experts"],
                "only_a": sorted(set(a["experts"]) - set(b["experts"])),
                "only_b": sorted(set(b["experts"]) - set(a["experts"])),
                "logit_margin_a": margin, "logit_margin_b": b["logit_margin"],
                "order_gap_a": a["order_gap"], "logit_drift": drift,
            }))
    aligned = sum(categories.values())
    flips = categories["different_set"]
    return {
        "paths": [first["path"], second["path"]],
        "runs": [first["run"], second["run"]],
        "same_source_file": first["run"].get("source_file") == second["run"].get("source_file"),
        "token_alignment": {"compared_positions": compared, "first_divergence": divergence,
                            "verified": bool(first["tokens"]) and bool(second["tokens"])},
        "rows": {"aligned": aligned, "excluded_after_token_divergence": excluded,
                 "only_in_first": len(set(left) - set(right)),
                 "only_in_second": len(set(right) - set(left)),
                 "duplicate_keys_ignored": left_duplicates + right_duplicates},
        "categories": dict(categories),
        "different_set_rate": _rounded(flips / aligned) if aligned else None,
        "per_layer": [{"layer": layer, **dict(counts)} for layer, counts in sorted(per_layer.items())],
        "flip_rate_by_reference_margin": [
            _rounded({"logit_margin": name, "rows": bin_rows[name], "different_set": bin_flips[name],
                      "rate": bin_flips[name] / bin_rows[name] if bin_rows[name] else None})
            for name, _, _ in bins],
        "reference_margin_at_set_changes": _quantiles(flip_margins),
        "reference_margin_without_set_change": _quantiles(unchanged_margins),
        "logit_drift": _quantiles(drifts),
        "set_changes_with_drift_at_least_margin": explained,
        "items": changed[offset:offset + limit], "changed_rows": len(changed),
        "offset": offset, "limit": limit, "has_more": offset + limit < len(changed),
        "omissions": [first["omissions"], second["omissions"]],
        "notes": [
            "The reference margin is the first trace's logit_margin for the aligned row.",
            "logit_drift is the largest absolute difference between the two rows' router logits.",
            "Rows at or after the first differing input token are excluded: their inputs differ.",
            NOTES[2],
        ],
    }


def routing_coverage(paths: list[str | Path], layers: list[int] | None = None,
                     permutations: int = 16, seed: int = 0, top_experts: int = 8,
                     expert_count: int | None = None) -> dict[str, Any]:
    """Expert slots used across traces and how the union grows as traces are added."""
    if not isinstance(paths, (list, tuple)) or not 1 <= len(paths) <= MAX_TRACES:
        raise ValueError(f"Provide 1..{MAX_TRACES} traces")
    _integer(permutations, "permutations", 0, 256)
    _integer(seed, "seed", 0, 2**31 - 1)
    _integer(top_experts, "top_experts", 1, 64)
    if expert_count is not None:
        _integer(expert_count, "expert_count", 1, MAX_EXPERTS)
    selected = _layer_filter(layers)
    used_by_trace: list[set[tuple[int, int]]] = []
    selections: Counter = Counter()
    weight_mass: Counter = Counter()
    layer_rows: Counter = Counter()
    widths: dict[int, set[int]] = {}
    traces, sequences = [], set()
    for path in paths:
        data = load_routing(path, selected)
        used: set[tuple[int, int]] = set()
        for row in data["rows"]:
            if row["experts"] is None:
                continue
            layer = row["layer"]
            layer_rows[layer] += 1
            if row["_experts_total"] is not None:
                widths.setdefault(layer, set()).add(row["_experts_total"])
            for slot, expert in enumerate(row["experts"]):
                used.add((layer, expert))
                selections[(layer, expert)] += 1
                if row["weights"] is not None:
                    weight_mass[(layer, expert)] += row["weights"][slot]
        used_by_trace.append(used)
        sequences.add(tuple(sorted(data["tokens"].items())))
        traces.append({"path": data["path"], "rows": sum(r["experts"] is not None for r in data["rows"]),
                       "slots": len(used), "source_file": data["run"].get("source_file"),
                       "backend_selection": data["run"].get("backend_selection")})
    experts_per_layer: dict[int, int | None] = {}
    for layer in sorted(layer_rows):
        known = widths.get(layer, set())
        if len(known) > 1:
            raise ValueError(f"Layer {layer} reports different expert counts across traces")
        experts_per_layer[layer] = next(iter(known)) if known else expert_count

    def curve(order):
        seen: set[tuple[int, int]] = set()
        sizes = []
        for trace in order:
            seen |= used_by_trace[trace]
            sizes.append(len(seen))
        return sizes

    count = len(used_by_trace)
    in_order = curve(range(count))
    generator = random.Random(seed)
    shuffled = [curve(generator.sample(range(count), count)) for _ in range(permutations)]
    if count > MAX_CURVE_POINTS:
        picks = sorted({round(i * (count - 1) / (MAX_CURVE_POINTS - 1)) for i in range(MAX_CURVE_POINTS)})
    else:
        picks = list(range(count))
    points = []
    for i in picks:
        point = {"traces": i + 1, "slots_in_given_order": in_order[i]}
        if shuffled:
            column = [sizes[i] for sizes in shuffled]
            point.update(slots_mean=_rounded(sum(column) / len(column)), slots_min=min(column),
                         slots_max=max(column))
        points.append(point)
    window = max(1, count // 10)
    tail_start = count - window
    tail_given = in_order[-1] - (in_order[tail_start - 1] if tail_start > 0 else 0)
    tail_mean = (sum(sizes[-1] - (sizes[tail_start - 1] if tail_start > 0 else 0) for sizes in shuffled)
                 / len(shuffled)) if shuffled else None
    total_slots = (sum(experts_per_layer.values())
                   if experts_per_layer and all(v is not None for v in experts_per_layer.values()) else None)
    distinct = len(set().union(*used_by_trace)) if used_by_trace else 0
    layer_reports = []
    for layer, width in experts_per_layer.items():
        counts = {expert: n for (l, expert), n in selections.items() if l == layer}
        picks_total = sum(counts.values())
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_experts]
        report = {"layer": layer, "rows": layer_rows[layer], "experts_used": len(counts),
                  "expert_count": width,
                  "most_selected": [_rounded({"expert": expert, "selections": n,
                                              "share": n / picks_total,
                                              "weight_mass": weight_mass.get((layer, expert))})
                                    for expert, n in ranked]}
        if width is not None:
            report["unused_experts"] = [e for e in range(width) if e not in counts]
        layer_reports.append(report)
    return {
        "traces": traces[:64], "trace_count": count, "traces_listed": min(count, 64),
        "distinct_token_sequences": len(sequences),
        "distinct_slots": distinct, "total_slots_in_observed_layers": total_slots,
        "fraction_used": _rounded(distinct / total_slots) if total_slots else None,
        "growth_curve": points, "permutations": permutations, "seed": seed,
        "new_slots_in_last_traces": {"traces": window, "given_order": tail_given,
                                     "mean_over_permutations": _rounded(tail_mean) if tail_mean is not None else None},
        "layers": layer_reports,
        "notes": [
            "Coverage counts experts selected on recorded rows only; an unselected expert is not "
            "proven unnecessary for other prompts.",
            "Before extracting a path model, the growth on new prompts matters: a curve that still "
            "rises in the last traces has not saturated.",
            "Repeated token sequences add rows but no new evidence; see distinct_token_sequences.",
        ],
    }


RESIDUAL_SITES = ("l_out", "ffn_out", "ffn_moe_out", "ffn_shexp_out", "ffn_shexp", "ffn_inp",
                  "ffn_norm", "attn_norm", "kqv_out", "attn_out")
EXPERT_OUTPUT_SITES = ("ffn_moe_down", "ffn_moe_weighted")
EXPERT_INNER_SITES = ("ffn_moe_gate", "ffn_moe_up", "ffn_moe_swiglu")
ROUTER_SCORE_SITES = ("ffn_moe_logits", "ffn_moe_probs")
ROUTER_SELECTION_SITES = ("ffn_moe_topk", "ffn_moe_weights")
SHARED_GATE_SITES = ("ffn_shexp_gate", "ffn_shexp_gate_inp")
SHARED_INNER_SITES = ("ffn_gate", "ffn_up", "ffn_swiglu")
ATTENTION_SITES = ("kq", "kq_soft_max")
BUDGET_SITES = (RESIDUAL_SITES + EXPERT_OUTPUT_SITES + EXPERT_INNER_SITES + ROUTER_SCORE_SITES
                + ROUTER_SELECTION_SITES + SHARED_GATE_SITES + SHARED_INNER_SITES + ATTENTION_SITES)


def capture_budget(model_path: str | Path, sites: list[str], tokens: int, n_kv: int | None = None,
                   blocks: list[int] | None = None, dtype: str = "f32",
                   max_tensor_bytes: int = 65536, max_total_bytes: int = 16777216) -> dict[str, Any]:
    """Bytes needed to record selected graph nodes, from the model's own dimensions.

    One event holds the rows of one submitted batch; ``tokens`` is that batch for the
    per-event check and the total token count for the overall estimate.
    """
    if not isinstance(sites, (list, tuple)) or not 1 <= len(sites) <= len(BUDGET_SITES):
        raise ValueError("sites must list known graph node names")
    unknown = sorted(set(sites) - set(BUDGET_SITES))
    if unknown:
        raise ValueError(f"Unknown sites {unknown}; known: {', '.join(BUDGET_SITES)}")
    _integer(tokens, "tokens", 1, 10**10)
    if n_kv is not None:
        _integer(n_kv, "n_kv", 1, 10**7)
    if dtype not in ("f32", "f16"):
        raise ValueError("dtype must be f32 (current tracer) or f16 (planned streaming)")
    _integer(max_tensor_bytes, "max_tensor_bytes", 1, 2**40)
    _integer(max_total_bytes, "max_total_bytes", 1, 2**50)
    with GGUF(Path(model_path)) as model:
        arch = model._meta_scalar("general.architecture")
        def dim(key):
            value = model._meta_scalar(f"{arch}.{key}")
            return value if type(value) is int and value > 0 else None
        dims = {"architecture": arch, "embedding": dim("embedding_length"), "blocks": dim("block_count"),
                "heads": dim("attention.head_count"), "experts": dim("expert_count"),
                "experts_used": dim("expert_used_count"),
                "expert_hidden": dim("expert_feed_forward_length"),
                "shared_hidden": dim("expert_shared_feed_forward_length")}
    if dims["embedding"] is None or dims["blocks"] is None:
        raise ValueError("The model does not declare embedding_length and block_count")
    chosen_blocks = sorted(set(blocks)) if blocks is not None else list(range(dims["blocks"]))
    if not chosen_blocks or any(type(b) is not int or not 0 <= b < dims["blocks"] for b in chosen_blocks):
        raise ValueError(f"blocks must be indexes in 0..{dims['blocks'] - 1}")
    width = 4 if dtype == "f32" else 2
    attention_kv = n_kv if n_kv is not None else tokens
    rows, warnings = [], []
    total = 0
    for site in dict.fromkeys(sites):
        if site in EXPERT_OUTPUT_SITES:
            elements = (dims["experts_used"] or 0) * dims["embedding"]
        elif site in EXPERT_INNER_SITES:
            elements = (dims["experts_used"] or 0) * (dims["expert_hidden"] or 0)
        elif site in ROUTER_SCORE_SITES:
            elements = dims["experts"] or 0
        elif site in ROUTER_SELECTION_SITES:
            elements = dims["experts_used"] or 0
        elif site in SHARED_GATE_SITES:
            elements = 1 if dims["shared_hidden"] else 0
        elif site in SHARED_INNER_SITES:
            elements = dims["shared_hidden"] or 0
        elif site in ATTENTION_SITES:
            elements = (dims["heads"] or 0) * attention_kv
        else:
            elements = dims["embedding"]
        if elements == 0:
            warnings.append(f"{site}: the model does not declare the dimensions this node needs")
        size = 4 if site == "ffn_moe_topk" else width
        per_token_block = elements * size
        event_bytes = per_token_block * tokens
        site_total = per_token_block * tokens * len(chosen_blocks)
        total += site_total
        rows.append({"site": site, "elements_per_token_and_block": elements,
                     "bytes_per_token_and_block": per_token_block, "bytes_per_event": event_bytes,
                     "bytes_total": site_total, "event_exceeds_max_tensor_bytes": event_bytes > max_tensor_bytes,
                     "grows_with_context": site in ATTENTION_SITES})
    if any(row["event_exceeds_max_tensor_bytes"] for row in rows):
        warnings.append("Some events exceed max_tensor_bytes: they would be saved as partial prefixes.")
    if total > max_total_bytes:
        warnings.append("The estimate exceeds max_total_bytes for one session.")
    if any(site in ATTENTION_SITES for site in sites) and n_kv is None:
        warnings.append("n_kv defaulted to tokens; the cache is padded, so attention needs at least this much.")
    return {"model_dimensions": dims, "dtype": dtype, "tokens": tokens, "n_kv": attention_kv,
            "blocks": chosen_blocks if len(chosen_blocks) <= 64 else f"{len(chosen_blocks)} blocks",
            "sites": rows, "bytes_total": total, "max_tensor_bytes": max_tensor_bytes,
            "max_total_bytes": max_total_bytes, "warnings": warnings,
            "notes": ["The current tracer saves numeric captures as F32; f16 plans a future streaming mode.",
                      "The last block of a prefill computes only the output rows unless all logits are requested.",
                      "Corpus-scale statistics should be aggregated while streaming, keeping only samples."]}
