"""Controlled dense Qwen2 FFN ablation and whole-block GGUF export."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path
import re
import struct
import tempfile

from .reader import GGUF


BLOCK = re.compile(r"blk\.(0|[1-9][0-9]*)\.(.+)")
BLOCK_COUNT_KEY = "qwen2.block_count"
FFN_WEIGHTS = {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}
ZEROABLE = {"F32", "F16", "BF16", "Q4_K", "Q5_K", "Q6_K"}
ZEROS = bytes(1024 * 1024)


def _write_zeros(out, count):
    while count:
        size = min(count, len(ZEROS))
        out.write(ZEROS[:size])
        count -= size


def _align(offset, alignment):
    return (offset + alignment - 1) // alignment * alignment


def _qwen2_layout(model, blocks):
    info = model.inspect()
    ranges = model.metadata_value_ranges()
    if model.version != 3 or info["arch"] != "qwen2" or any(key.startswith("split.") for key in ranges):
        raise ValueError("Expected a single dense Qwen2 GGUF v3 without split metadata")
    if not model.validate()["complete"]:
        raise ValueError("Source GGUF did not pass full tensor layout validation")
    count = info["n_layers"]
    if info["n_layers_source"] != "metadata" or ranges.get(BLOCK_COUNT_KEY, (None,))[0] != 4:
        raise ValueError("Expected an explicit UINT32 Qwen2 block count")
    ids = set(blocks)
    if not blocks or len(ids) != len(blocks) or any(not 0 <= block < count for block in ids):
        raise ValueError(f"Specify distinct block IDs from 0 to {count - 1}")
    tensors = []
    groups = defaultdict(dict)
    for offset in range(0, model.tensor_count, 200):
        for entry in model.tensors(offset=offset, limit=200)["items"]:
            name = entry["name"]
            match = BLOCK.fullmatch(name)
            if name.startswith("blk.") and not match:
                raise ValueError(f"Unsupported Qwen2 block tensor name: {name}")
            if match:
                groups[int(match[1])][match[2]] = entry
            tensors.append((match, entry))
    if (len(groups) != count or any(block >= count for block in groups)
            or any(not FFN_WEIGHTS <= group.keys() for group in groups.values())):
        raise ValueError("Qwen2 blocks must be consecutive and each must have gate, up and down weights")
    return count, ranges, tensors, groups


@contextmanager
def _output_model(destination):
    path = Path(destination).expanduser().absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Destination already exists: {path}")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        with GGUF(tmp) as result:
            if not result.validate()["complete"]:
                raise ValueError("Generated GGUF failed structural validation")
        # Atomic, no replacement, including a destination created during the copy.
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def ablate_ffn(source, destination, blocks):
    """Zero the Qwen2 FFN down projection weights in a separate model."""
    blocks = tuple(blocks)
    with GGUF(source) as model:
        _, _, _, groups = _qwen2_layout(model, blocks)
        targets = []
        for block in blocks:
            group = groups[block]
            down, gate, up = (group[f"ffn_{part}.weight"] for part in ("down", "gate", "up"))
            # Qwen2's FFN down projection is bias-free. An unexpected auxiliary
            # tensor would make the intervention ambiguous.
            if any(name.startswith("ffn_down.") and name != "ffn_down.weight" for name in group):
                raise ValueError(f"Unsupported FFN down auxiliary tensor in block {block}")
            if (down["type"] not in ZEROABLE or len(down["dimensions"]) != 2 or
                    gate["dimensions"] != up["dimensions"] or gate["dimensions"] != down["dimensions"][::-1]):
                raise ValueError(f"Unsupported FFN layout in block {block}")
            targets.append(down)
        position = 0
        with _output_model(destination) as out:
            for tensor in sorted(targets, key=lambda tensor: tensor["file_offset"]):
                start = tensor["file_offset"]
                model.copy_bytes(out, position, start - position)
                _write_zeros(out, tensor["nbytes"])
                position = start + tensor["nbytes"]
            model.copy_bytes(out, position, model.size_bytes - position)
        return {"architecture": "qwen2", "method": "zero_ffn_down",
                "blocks": sorted(blocks), "tensors": [tensor["name"] for tensor in targets],
                "bytes": model.size_bytes, "output": str(Path(destination).expanduser().absolute())}


def drop_blocks(source, destination, blocks):
    """Remove whole dense Qwen2 blocks and byte-copy all retained tensors."""
    blocks = tuple(blocks)
    with GGUF(source) as model:
        count, ranges, tensors, _ = _qwen2_layout(model, blocks)
        removed = set(blocks)
        if len(removed) == count:
            raise ValueError("At least one block must remain")
        # Qwen2's validated input here uses scalar architecture settings. Per-layer
        # arrays would need to be projected to the new block index space.
        if any(key.startswith("qwen2.") and spec[0] == 9 for key, spec in ranges.items()):
            raise ValueError("Qwen2 architecture arrays require an explicit remapping policy")
        retained = [block for block in range(count) if block not in removed]
        new_index = {block: index for index, block in enumerate(retained)}
        directory = []
        position = 0
        for match, tensor in tensors:
            name = tensor["name"]
            if match:
                old = int(match[1])
                if old in removed:
                    continue
                name = f"blk.{new_index[old]}.{match[2]}"
            offset = _align(position, model.alignment)
            directory.append((name, offset, tensor))
            position = offset + tensor["nbytes"]

        with _output_model(destination) as out:
            out.write(struct.pack("<4sIQQ", b"GGUF", model.version, len(directory), model.metadata_count))
            _, count_start, count_end = ranges[BLOCK_COUNT_KEY]
            model.copy_bytes(out, 24, count_start - 24)
            out.write(struct.pack("<I", len(retained)))
            model.copy_bytes(out, count_end, model.metadata_end - count_end)
            for name, offset, tensor in directory:
                encoded = name.encode("utf-8")
                dims = tensor["dimensions"]
                out.write(struct.pack("<Q", len(encoded)))
                out.write(encoded)
                out.write(struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, tensor["type_id"], offset))
            start = _align(out.tell(), model.alignment)
            _write_zeros(out, start - out.tell())
            for _, offset, tensor in directory:
                _write_zeros(out, start + offset - out.tell())
                model.copy_bytes(out, tensor["file_offset"], tensor["nbytes"])
            result_bytes = out.tell()
        return {"architecture": "qwen2", "method": "drop_blocks",
                "blocks_removed": sorted(removed), "blocks_retained": retained,
                "original_bytes": model.size_bytes, "bytes": result_bytes,
                "output": str(Path(destination).expanduser().absolute())}
