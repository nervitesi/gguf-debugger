"""Compare bounded, matching tensor captures after verifying fixed-token inputs."""
from __future__ import annotations

import math
from pathlib import Path
import struct

from .logits import compare_runs
from .traces import _read_activation, iter_events

FORMATS = {"f32": "f", "f16": "e", "bf16": "H", "i32": "i", "i64": "q"}


def compare_captures(reference, candidate):
    logits = compare_runs(reference, [candidate])
    paths = [Path(path).expanduser().resolve(strict=True) for path in (reference, candidate)]
    records = []
    for path in paths:
        events = iter_events(path, max_scan_bytes=1024**3)
        run = next(events)
        tensors = [(index, row) for index, row in enumerate(events, start=1) if row.get("event") == "tensor"]
        records.append((run, tensors))
    if len(records[0][1]) != len(records[1][1]):
        raise ValueError("Tensor event counts differ")
    rows, verified = [], 0
    for (ai, a), (bi, b) in zip(records[0][1], records[1][1]):
        keys = ("graph_epoch", "phase", "name", "op", "dtype", "shape", "capture_layout", "captured_bytes", "capture_partial")
        if any(a.get(key) != b.get(key) for key in keys):
            raise ValueError(f"Tensor capture order, shape or coverage differs at {ai}/{bi}")
        size = a.get("captured_bytes", 0)
        row = {"reference_trace_index": ai, "candidate_trace_index": bi,
               **{key: a.get(key) for key in ("graph_epoch", "phase", "name", "capture_partial")}}
        if not size:
            row["status"] = "no_payload"
            rows.append(row)
            continue
        if (a.get("dtype") not in FORMATS or a.get("capture_layout") != "ggml_logical_axis_0_fastest" or
                size > 16*1024*1024 or size < 0 or verified+size > 512*1024*1024):
            raise ValueError("Tensor verification exceeds supported dtype/layout/byte limits")
        verified += size
        raw = []
        for path, index, event, run in zip(paths, (ai, bi), (a, b), (records[0][0], records[1][0])):
            info = _read_activation(path, index, event, run["tensor_data_byte_order"], 0, 0)
            with Path(info["data_file"]).open("rb") as handle:
                handle.seek(info["file_offset"])
                data = handle.read(size)
            if len(data) != size:
                raise ValueError("Truncated tensor capture during verification")
            raw.append(data)
        dtype = a["dtype"]
        width = struct.calcsize(FORMATS[dtype])
        equal = raw[0] == raw[1] and records[0][0]["tensor_data_byte_order"] == records[1][0]["tensor_data_byte_order"]
        maximum = squared = 0.0
        changed = nonfinite = finite = 0
        if not equal:
            def values(data, run):
                endian = "<" if run["tensor_data_byte_order"] == "little" else ">"
                for (value,) in struct.iter_unpack(endian+FORMATS[dtype], data):
                    yield struct.unpack("<f", struct.pack("<I", value << 16))[0] if dtype == "bf16" else value
            for av, bv in zip(values(raw[0], records[0][0]), values(raw[1], records[1][0])):
                if not math.isfinite(av) or not math.isfinite(bv):
                    nonfinite += av != bv and not (math.isnan(av) and math.isnan(bv))
                    continue
                delta = bv-av
                changed += delta != 0
                maximum = max(maximum, abs(delta))
                squared += delta*delta
                finite += 1
        row.update(status="compared", bytes=size, elements=size//width, bitwise_equal=equal,
                   different_finite_values=changed, nonfinite_mismatches=nonfinite,
                   max_abs=maximum, rmse=math.sqrt(squared/finite) if finite else 0.0)
        rows.append(row)
    compared = [row for row in rows if row["status"] == "compared"]
    return {"logits": logits, "tensor_rows": rows, "compared_tensors": len(compared),
            "unavailable_tensors": len(rows)-len(compared), "bytes_compared_per_run": verified,
            "different_tensors": sum(not row["bitwise_equal"] for row in compared),
            "partial_tensors": sum(bool(row["capture_partial"]) for row in compared),
            "scope": "captured logical values only; uncaptured tensor regions are not compared"}
