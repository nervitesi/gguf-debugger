"""Compare recorded weight operands with another GGUF, without executing a model."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import struct

from .provenance import source_stat
from .reader import GGUF


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(value, low, high, name):
    require(type(value) is int and low <= value <= high, "Invalid " + name)
    return value


def decode(raw, kind, width):
    """Pinned Q3_K layout, GGML authors/MIT; F32 rounds match the stored decoder."""
    if kind == "f32":
        require(len(raw) == 4*width, "Incomplete F32 row")
        values = list(struct.unpack(f"<{width}f", raw))
    else:
        require(kind == "q3_k" and width % 256 == 0 and len(raw) == width//256*110,
                "Expected complete Q3_K blocks")
        values = []
        for offset in range(0, len(raw), 110):
            block = raw[offset:offset+110]
            delta = struct.unpack_from("<e", block, 108)[0]
            require(math.isfinite(delta), "Nonfinite Q3_K scale")
            scales = [((block[96+g % 8] >> (4*(g//8))) & 15)
                      + (((block[104+g % 4] >> (2*(g//4))) & 3) << 4) - 32 for g in range(16)]
            for i in range(256):
                q = ((block[32+32*(i//128)+i % 32] >> (2*((i % 128)//32))) & 3)
                q -= 0 if block[i % 32] & (1 << (i//32)) else 4
                values.append(struct.unpack("<f", struct.pack("<f", delta*scales[i//16]*q))[0])
    require(all(math.isfinite(x) for x in values), "Nonfinite decoded weight")
    return values


def q3_codes(raw, width):
    codes = []
    for i in range(width):
        block, local = i//256*110, i % 256
        low = (raw[block+32+32*(local//128)+local % 32] >> (2*((local % 128)//32))) & 3
        codes.append(low-(0 if raw[block+local % 32] & (1 << (local//32)) else 4))
    return codes


@lru_cache(maxsize=8)
def _tensor_directory(path, stamp, name):
    # Retain only the requested metadata, never an open model or weight payload.
    with GGUF(path) as model:
        return model.tensor(name)


def compare_recording(recording_file, reference_file, allowed_file):
    """<=4 rows x128 preview; <=64KiB total operand/model payload reads."""
    recording = allowed_file(recording_file)
    reference = allowed_file(reference_file)
    require(recording.stat().st_size <= 256*1024, "Recording exceeds256KiB")
    stamps = {recording: source_stat(recording), reference: source_stat(reference)}
    raw_json = recording.read_bytes()
    packet = json.loads(raw_json)
    view, mapping = packet["weight_view"], packet["file_mapping"]
    require(view.get("status") == "observed" and view.get("operands_recorded") is True
            and view.get("data_byte_order") == "little" and mapping.get("status") == "mapped",
            "Use a complete recorded weight view with GGUF mapping")
    require(view.get("activation_revision") == 0, "Edited activation snapshots require a separate causal comparison")
    source = allowed_file(mapping["source"])
    stamps[source] = source_stat(source)
    require(stamps[source] == mapping["source_stat"], "Recorded source identity changed")
    kind = str(view["weight_type"]).lower()
    require(kind in ("f32", "q3_k"), "This comparison supports F32 and Q3_K weights")
    shape = view["weight_shape"]
    require(len(shape) == 4 and shape[3] == 1, "Unsupported recorded shape")
    width = integer(shape[0], 1, 8192, "width")
    hidden = integer(shape[1], 1, 2000000, "height")
    experts = integer(shape[2], 1, 1024, "expert count")
    rows = view["rows"]
    require(isinstance(rows, list) and 1 <= len(rows) <= 4, "Use1..4 recorded rows")
    start = integer(view["column_start"], 0, width-1, "column start")
    count = integer(view["column_count"], 1, min(128, width-start), "column count")
    first = integer(view["row_start"], 0, hidden-len(rows), "row start")
    matrix = integer(view.get("matrix_expert_id") if view.get("matrix_expert_id") is not None else 0,
                     0, experts-1, "matrix expert")
    original = integer(view.get("original_expert_id") if view.get("original_expert_id") is not None else matrix,
                       0, 1023, "original expert")
    if experts > 1:
        require(view.get("routing_matrix_id_space") == "original" and matrix == original,
                "Compact maps need a separately verified reference mapping")
    row_bytes = width*4 if kind == "f32" else width//256*110
    require(kind == "f32" or width % 256 == 0, "Incomplete Q3_K width")
    budget = width*4 + 3*len(rows)*row_bytes
    require(budget <= 65536, "Comparison exceeds64KiB payload budget")

    def storage(item, expected):
        require(type(item["bytes"]) is int and item["bytes"] == expected, "Wrong operand byte count")
        offset = integer(item["offset_bytes"], 0, 2**63-1, "operand offset")
        name = item["data_file"]
        require(isinstance(name, str) and Path(name).name == name and name.endswith(".jsonl.data.bin"),
                "Operand must be an adjacent trace sidecar")
        candidate = recording.parent/name
        require(not candidate.is_symlink(), "Operand sidecar symlinks are unsupported")
        path = allowed_file(str(candidate))
        require(path.parent == recording.parent, "Operand sidecar outside recording directory")
        stamps.setdefault(path, source_stat(path))
        with path.open("rb") as file:
            file.seek(offset)
            raw = file.read(expected)
        require(len(raw) == expected, "Truncated recorded operand")
        return raw

    input_raw = storage(view["input_storage"], width*4)
    inputs = struct.unpack(f"<{width}f", input_raw)
    require(all(math.isfinite(x) for x in inputs), "Nonfinite recorded input")
    require(view["input_values"] == list(inputs[start:start+count]), "Recorded input preview mismatch")
    result_rows = []
    tensor = _tensor_directory(str(source), tuple(stamps[source].items()), view["weight_name"])
    target = _tensor_directory(str(reference), tuple(stamps[reference].items()), view["weight_name"])
    for item in (tensor, target):
        require(item["layout_valid"] and item["type"].lower() == kind
                and item["dimensions"]+[1]*(4-len(item["dimensions"])) == shape,
                "Reference/source tensor type or geometry differs")
    require(mapping["tensor"] == view["weight_name"] and mapping["row_bytes"] == row_bytes
            and len(mapping["rows"]) == len(rows), "Recording mapping mismatch")
    with source.open("rb") as left, reference.open("rb") as right:
        for index, (row, mapped) in enumerate(zip(rows, mapping["rows"])):
            channel = first+index
            require(row["output_channel"] == mapped["output_channel"] == channel, "Reordered output rows")
            offset = tensor["file_offset"]+(matrix*hidden+channel)*row_bytes
            target_offset = target["file_offset"]+(original*hidden+channel)*row_bytes
            require(mapped["row_file_offset"] == offset, "Recorded GGUF row offset mismatch")
            recorded = storage(row["weight_storage"], row_bytes)
            left.seek(offset)
            require(left.read(row_bytes) == recorded, "Recorded weights differ from unchanged source")
            right.seek(target_offset)
            raw_reference = right.read(row_bytes)
            a, b = decode(recorded, kind, width), decode(raw_reference, kind, width)
            require(row["weights"] == a[start:start+count], "Recorded weight preview mismatch")
            dot_a, dot_b = (sum(w*x for w,x in zip(weights, inputs)) for weights in (a,b))
            require(type(row["decoded_f32_dot"]) in (int,float)
                    and math.isfinite(row["decoded_f32_dot"])
                    and abs(dot_a-row["decoded_f32_dot"]) <= 1e-8, "Recorded decoded dot mismatch")
            observed = row["observed_output"]
            require(type(observed) in (int,float) and math.isfinite(observed), "Invalid recorded output")
            delta = [x-y for x,y in zip(a,b)]
            contributions = [d*x for d,x in zip(delta,inputs)]
            top = sorted(range(width), key=lambda c: -abs(contributions[c]))[:8]
            result_rows.append({"output_channel": channel, "source_row_file_offset": offset,
                "reference_row_file_offset": target_offset,
                "changed_encoded_bytes": sum(x!=y for x,y in zip(recorded,raw_reference)),
                "changed_q3_codes": sum(x!=y for x,y in zip(q3_codes(recorded,width),q3_codes(raw_reference,width))) if kind == "q3_k" else None,
                "changed_q3_scale_bytes": sum(recorded[o+i]!=raw_reference[o+i] for o in range(0,row_bytes,110) for i in range(96,110)) if kind == "q3_k" else None,
                "changed_decoded_coefficients": sum(x!=y for x,y in zip(a,b)),
                "recorded_decoded_f32_dot": dot_a, "estimated_reference_decoded_f32_dot": dot_b,
                "delta_dot_recorded_minus_reference": sum(contributions),
                "actual_recorded_output": observed, "recorded_decoded_minus_actual": dot_a-observed,
                "delta_weights_preview": delta[start:start+count],
                "top_delta_contributions": [{"column": c, "delta_weight": delta[c], "input": inputs[c],
                                              "delta_product": contributions[c]} for c in top],
                "recorded_row_sha256": hashlib.sha256(recorded).hexdigest(),
                "reference_row_sha256": hashlib.sha256(raw_reference).hexdigest()})
    require(all(source_stat(path) == stamp for path,stamp in stamps.items()), "An input changed during comparison")
    return {"status": "compared_recorded_operands", "snapshot_is_current": False, "pause_id": None,
            "recording": str(recording), "recording_sha256": hashlib.sha256(raw_json).hexdigest(),
            "reference": str(reference), "reference_stat": stamps[reference], "graph_epoch": view["graph_epoch"],
            "original_expert_id": original, "weight_type": kind, "payload_bytes_read": budget,
            "column_start": start, "column_count": count, "rows": result_rows, "model_processes": 0,
            "scope": "Historical snapshot and identical saved F32 input. Full-row decoded-weight delta dot is a numerical estimate, not a new kernel output, downstream logit change or causal proof. No weights written."}
