"""Persist an explicit nonlinear gate-key branch; it is not a standard LoRA."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct

from .expert_bundle import _string
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model


def gate_source_identity(source):
    source = Path(source)
    return {"size_bytes": source.stat().st_size, "stat": source_stat(source)}


def gate_adapter_weights(source, adapter_file):
    """Read this project's original-ID rank-one matrices, with strict bounds."""
    source, adapter_file = Path(source), Path(adapter_file)
    if not 0 < source.stat().st_size <= 16 * 1024**3:
        raise ValueError("Gate-key source exceeds 16 GiB")
    if not 0 < adapter_file.stat().st_size <= 32 * 1024**2:
        raise ValueError("Gate adapter exceeds 32 MiB")
    with GGUF(source) as model, GGUF(adapter_file) as adapter:
        kind = adapter._meta_scalar("adapter.type")
        nonlinear = kind == "gate_key"
        expected_method = "rank_one_original_expert_gate_key_v1" if nonlinear else "rank_one_original_expert_gate_v1"
        if (model._meta_scalar("general.architecture") != "qwen2moe" or
                adapter._meta_scalar("general.architecture") != "qwen2moe" or
                adapter._meta_scalar("general.type") != "adapter" or kind not in ("lora", "gate_key") or
                adapter._meta_scalar("debugger.edit.method") != expected_method or
                adapter.tensor_count != 2 or not adapter.validate()["complete"] or
                any(k.startswith("adapter.alora.") for k in adapter.metadata_value_ranges())):
            raise ValueError("Expected a complete original-ID rank-one gate adapter from this project")
        if not nonlinear and adapter._meta_scalar("adapter.lora.alpha") != 1:
            raise ValueError("Gate LoRA alpha must equal its rank one")
        activation = adapter._meta_scalar("debugger.gate_key.activation") if nonlinear else "linear"
        if activation not in ("linear", "relu") or (nonlinear and adapter._meta_scalar("debugger.gate_key.schema") != "1"):
            raise ValueError("Unsupported gate-key schema or activation")
        block = model._meta_scalar("qwen2moe.block_count") - 1
        width, hidden, count = model.tensor(f"blk.{block}.ffn_gate_exps.weight")["dimensions"]
        if not (1 <= width <= 4096 and 1 <= hidden <= 8192 and 1 <= count <= 64 and
                count == model._meta_scalar("qwen2moe.expert_count")):
            raise ValueError("Gate dimensions exceed supported bounds")
        selected = json.loads(adapter._meta_scalar("debugger.edit.original_expert_ids"))
        if (not isinstance(selected, list) or not selected or
                any(type(e) is not int or not 0 <= e < count for e in selected) or
                len(set(selected)) != len(selected)):
            raise ValueError("Invalid original expert IDs")
        raw, matrices = {}, {}
        for part, shape in (("a", [width, 1, count]), ("b", [1, hidden, count])):
            name = f"blk.{block}.ffn_gate_exps." + (f"key_{part}" if nonlinear else f"weight.lora_{part}")
            tensor = adapter.tensor(name)
            if tensor["type_id"] != 0 or tensor["dimensions"] != shape:
                raise ValueError("Expected complete F32 rank-one gate matrices")
            with adapter_file.open("rb") as handle:
                handle.seek(tensor["file_offset"]); data = handle.read(tensor["nbytes"])
            values = struct.unpack(f"<{len(data)//4}f", data)
            if any(not math.isfinite(v) or abs(v) > 16 for v in values):
                raise ValueError("Gate weights must be finite and within +/-16")
            size = width if part == "a" else hidden
            if any(any(values[e*size:(e+1)*size]) for e in range(count) if e not in selected):
                raise ValueError("An unselected gate expert is nonzero")
            raw[part], matrices[part] = data, values
        return {"block": block, "width": width, "hidden": hidden, "count": count,
                "expert_ids": sorted(selected), "activation": activation, "kind": kind,
                "source_sha256": adapter._meta_scalar("debugger.edit.source_sha256"),
                "source_identity": json.loads(adapter._meta_scalar("debugger.gate_key.source_identity")) if nonlinear else None,
                "raw": raw, "matrices": matrices}


def validate_gate_key_binding(source, adapter_file):
    """Cheap per-run identity check of a source hashed when the adapter was saved.

    Moving the base to another inode requires re-export, which checks its SHA256.
    This prevents silently applying a saved key to changed same-shaped weights.
    """
    weights = gate_adapter_weights(source, adapter_file)
    if weights["kind"] != "gate_key" or weights["source_identity"] != gate_source_identity(source):
        raise ValueError("Gate-key source identity changed; re-export against the verified base")
    return weights


def export_gate_activation(source, adapter_file, output, activation="relu"):
    """Copy A/B bit for bit, changing only the explicitly saved branch operation."""
    if activation not in ("linear", "relu"):
        raise ValueError("Activation must be linear or relu")
    source, adapter_file = (Path(p).expanduser().resolve(strict=True) for p in (source, adapter_file))
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    identity, adapter_stamp = gate_source_identity(source), source_stat(adapter_file)
    weights = gate_adapter_weights(source, adapter_file)
    source_hash = _sha256(source)
    if weights["source_sha256"] != source_hash:
        raise ValueError("Gate adapter's source SHA256 does not match the base")
    adapter_hash = _sha256(adapter_file)
    metadata = {"general.type": "adapter", "general.architecture": "qwen2moe", "adapter.type": "gate_key",
                "debugger.edit.method": "rank_one_original_expert_gate_key_v1",
                "debugger.edit.source_sha256": source_hash,
                "debugger.edit.original_expert_ids": json.dumps(weights["expert_ids"]),
                "debugger.gate_key.schema": "1", "debugger.gate_key.activation": activation,
                "debugger.gate_key.source_identity": json.dumps(identity, sort_keys=True),
                "debugger.gate_key.parent_sha256": adapter_hash,
                "debugger.gate_key.scope": "full original base plus gate-key branch; project runtime required; re-export after moving the base; not a merged LoRA or standalone model"}
    w, h, c, block = (weights[k] for k in ("width", "hidden", "count", "block"))
    tensors = [(f"blk.{block}.ffn_gate_exps.key_a", [w, 1, c], weights["raw"]["a"]),
               (f"blk.{block}.ffn_gate_exps.key_b", [1, h, c], weights["raw"]["b"])]
    with _output_model(output) as handle:
        handle.write(struct.pack("<4sIQQ", b"GGUF", 3, 2, len(metadata)))
        for key, value in metadata.items():
            handle.write(_string(key) + struct.pack("<I", 8) + _string(value))
        position, offsets = 0, []
        for name, shape, data in tensors:
            position = (position+31)//32*32; offsets.append(position)
            handle.write(_string(name)+struct.pack("<I3QIQ", 3, *shape, 0, position)); position += len(data)
        handle.write(bytes((-handle.tell()) % 32)); start = handle.tell()
        for (_, _, data), offset in zip(tensors, offsets):
            handle.write(bytes(start+offset-handle.tell())); handle.write(data)
        if identity != gate_source_identity(source) or adapter_stamp != source_stat(adapter_file):
            raise ValueError("Source or adapter changed during gate-key export")
    return {"output": str(output), "bytes": output.stat().st_size, "sha256": _sha256(output),
            "source": str(source), "source_sha256": source_hash, "source_identity": identity,
            "parent_adapter": str(adapter_file), "parent_sha256": adapter_hash,
            "block": block, "expert_ids": weights["expert_ids"], "activation": activation,
            "A_B_bitwise_unchanged": True, "runtime": "gguf-trace --gate-key FILE",
            "scope": metadata["debugger.gate_key.scope"]}
