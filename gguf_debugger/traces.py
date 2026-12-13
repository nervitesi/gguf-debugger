"""Streaming, bounded queries over the native collector's JSONL output."""
from __future__ import annotations

import json
import math
import struct
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

MAX_LINE_BYTES = 2 * 1024 * 1024
DEFAULT_SCAN_BYTES = 128 * 1024 * 1024


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def iter_events(path: str | Path, max_scan_bytes: int = DEFAULT_SCAN_BYTES) -> Iterator[dict[str, Any]]:
    """Incomplete trailing records in a running trace are left for the next query."""
    if not 1 <= max_scan_bytes <= 1024 * 1024 * 1024:
        raise ValueError("max_scan_bytes must be between 1 and 1 GiB")
    scanned = 0
    with Path(path).open("rb") as source:
        line_number = 0
        while scanned < max_scan_bytes:
            raw = source.readline(min(MAX_LINE_BYTES + 1, max_scan_bytes - scanned + 1))
            if not raw:
                return
            line_number += 1
            scanned += len(raw)
            if scanned > max_scan_bytes:
                return
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError(f"Trace line {line_number} exceeds 2 MiB")
            if not raw.endswith(b"\n"):
                return
            if not raw.strip():
                continue
            try:
                value = json.loads(raw, parse_constant=_reject_constant)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"Invalid JSON at trace line {line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Trace line {line_number} is not a JSON object")
            yield value


def event_kind(event: dict[str, Any]) -> str:
    return str(event.get("event", event.get("kind", "unknown")))


def trace_events(path: str | Path, pattern: str = "", offset: int = 0, limit: int = 20,
                 kind: str = "", max_scan_bytes: int = DEFAULT_SCAN_BYTES,
                 graph_epoch: int | None = None) -> dict[str, Any]:
    if offset < 0 or offset > 1_000_000 or not 1 <= limit <= 200:
        raise ValueError("offset must be 0..1000000 and limit 1..200")
    if len(pattern) > 256 or len(kind) > 64:
        raise ValueError("Filter too long")
    if graph_epoch is not None and (not isinstance(graph_epoch, int) or isinstance(graph_epoch, bool)
                                    or graph_epoch < 1):
        raise ValueError("graph_epoch must be a positive integer")
    items: list[dict[str, Any]] = []
    matching = 0
    scanned_events = 0
    more = False
    for index, event in enumerate(iter_events(path, max_scan_bytes)):
        scanned_events += 1
        if kind and event_kind(event) != kind:
            continue
        if graph_epoch is not None and event.get("graph_epoch") != graph_epoch:
            continue
        if pattern and pattern not in str(event.get("name", "")):
            continue
        if matching >= offset:
            if len(items) == limit:
                more = True
                break
            items.append({"trace_index": index, **event})
        matching += 1
    size = Path(path).stat().st_size
    return {"path": str(Path(path).resolve()), "items": items, "offset": offset,
            "limit": limit, "has_more": more, "scanned_events": scanned_events,
            "scan_budget_bytes": max_scan_bytes, "file_bytes": size,
            "scan_budget_may_truncate": size > max_scan_bytes,
            "note": "Event indexes refer to complete JSONL records; an unfinished final line is ignored."}


def trace_summary(path: str | Path, max_scan_bytes: int = DEFAULT_SCAN_BYTES) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    names: Counter[str] = Counter()
    layers: Counter[str] = Counter()
    run = None
    ending = None
    token_preview: list[dict[str, Any]] = []
    capped_groups = False
    for event in iter_events(path, max_scan_bytes):
        kind = event_kind(event)
        counts[kind] += 1
        if kind == "run" and run is None:
            run = event
        elif kind == "summary":
            ending = event
        elif kind == "token" and len(token_preview) < 128:
            token_preview.append(event)
        elif kind == "tensor":
            name = str(event.get("name", ""))
            if name in names or len(names) < 512:
                names[name] += 1
            else:
                capped_groups = True
            layer = str(event.get("layer", "unknown"))
            if layer in layers or len(layers) < 512:
                layers[layer] += 1
            else:
                capped_groups = True
    source = Path(path)
    size = source.stat().st_size
    with source.open("rb") as handle:
        if size:
            handle.seek(-1, 2)
            incomplete_tail = handle.read(1) != b"\n"
        else:
            incomplete_tail = False
    return {"path": str(source.resolve()), "file_bytes": size,
            "counts": dict(counts), "run": run, "summary": ending,
            "tensor_names": dict(names), "layers": dict(layers),
            "token_preview": token_preview, "groups_capped": capped_groups,
            "incomplete_final_line": incomplete_tail,
            "scan_budget_bytes": max_scan_bytes, "scan_budget_may_truncate": size > max_scan_bytes,
            "capture_is_partial": True,
            "note": "A trace is an observation of selected graph nodes, not a proof of causal necessity or a resumable model checkpoint."}


def activation_read(path: str | Path, trace_index: int, start: int = 0, count: int = 16) -> dict[str, Any]:
    """Read a bounded slice of the exact activation bytes saved for one event.

    ``trace_index`` is the complete-record index emitted by ``trace_events``.
    This does not read the original model, execute inference, or reconstruct
    values that were omitted by the capture byte limits.
    """
    if (not isinstance(trace_index, int) or isinstance(trace_index, bool) or
            not 0 <= trace_index <= 1_000_000):
        raise ValueError("trace_index must be 0..1000000")
    if (not isinstance(start, int) or isinstance(start, bool) or start < 0 or
            not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 4096):
        raise ValueError("start must be nonnegative and count 0..4096")
    endian = None
    target = None
    for index, event in enumerate(iter_events(path)):
        if event_kind(event) == "run":
            endian = event.get("tensor_data_byte_order")
        if index == trace_index:
            target = event
            break
    if target is None:
        raise ValueError("Trace index not found within the complete-record scan budget")
    return _read_activation(path, trace_index, target, endian, start, count)


def _read_activation(path, trace_index, target, endian, start, count):
    if event_kind(target) != "tensor" or not target.get("data_file"):
        raise ValueError("This event has no saved binary activation; record with --save-tensor-data.")
    dtype = str(target.get("dtype", "")).lower()
    formats = {"f32": "f", "f16": "e", "bf16": "H", "i32": "i", "i64": "q"}
    if dtype not in formats or endian not in ("little", "big"):
        raise ValueError("Unsupported or unspecified activation dtype/byte order")
    fmt = ("<" if endian == "little" else ">") + formats[dtype]
    width = struct.calcsize(fmt)
    source = Path(path).resolve()
    saved_name = target["data_file"]
    expected = Path(str(source) + ".data.bin")
    if not isinstance(saved_name, str) or saved_name != expected.name:
        raise ValueError("Activation data_file must be the native trace's adjacent .data.bin sidecar")
    sidecar = source.parent / saved_name
    if sidecar.is_symlink():
        raise ValueError("Activation sidecar symlinks are not accepted")
    sidecar = sidecar.resolve(strict=True)
    if sidecar.parent != source.parent:
        raise ValueError("Activation sidecar is outside the trace directory")
    offset, captured = target.get("data_offset_bytes"), target.get("captured_bytes")
    if (not isinstance(offset, int) or isinstance(offset, bool) or offset < 0 or
            not isinstance(captured, int) or isinstance(captured, bool) or captured < 0 or captured % width):
        raise ValueError("Invalid activation byte range")
    elements = captured // width
    if start > elements:
        raise ValueError("start is beyond the saved prefix; uncaptured values cannot be reconstructed")
    actual_count = min(count, elements - start)
    with sidecar.open("rb") as handle:
        if offset + captured > sidecar.stat().st_size:
            raise ValueError("Activation sidecar is truncated or its latest payload is not yet flushed")
        handle.seek(offset + start * width)
        raw = handle.read(actual_count * width)
    if len(raw) != actual_count * width:
        raise ValueError("Truncated activation payload")
    values = []
    for item in struct.iter_unpack(fmt, raw):
        value = item[0]
        if dtype == "bf16":
            value = struct.unpack(">f", struct.pack(">I", value << 16))[0]
        if isinstance(value, float) and not math.isfinite(value):
            value = "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        values.append(value)
    return {"trace_index": trace_index, "name": target.get("name"), "dtype": dtype,
            "run_id": target.get("run_id"), "graph_epoch": target.get("graph_epoch"),
            "tensor_id": target.get("tensor_id"), "capture_layout": target.get("capture_layout"),
            "byte_order": endian, "start": start, "count": actual_count, "requested_count": count,
            "saved_elements": elements, "capture_partial": target.get("capture_partial", True),
            "values": values, "data_file": str(sidecar), "file_offset": offset + start * width,
            "bytes_read": len(raw), "note": "Exact stored activation bytes for this prefix; not the complete model state."}
