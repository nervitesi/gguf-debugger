"""Bounded, read-only GGUF v2/v3 inspection using the Python standard library.

Opening a model reads its directory and bounded metadata previews, never its weight
payload. Tensor samples use seek/read; only ``fingerprint()`` deliberately streams
the entire file. Tensor dimensions are returned in GGML order (dimension 0 is
contiguous), not NumPy/PyTorch order. No model execution or dequantization occurs.

Format and type-size references, checked 2026-11-26:
  https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
  https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h
  https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py
The type table is a snapshot. Unknown/removed types remain inspectable but their
payload length is unknown, and they cannot be sampled as if their layout were known.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import math
import os
from pathlib import Path
import re
import stat
import struct
import threading
from typing import Any


# Public limits make resource bounds visible to callers; no limit depends on the
# model's declared parameter count. Large fixed-width arrays are skipped directly.
MAX_TENSORS = 100_000
MAX_METADATA_ENTRIES = 20_000
MAX_DIRECTORY_BYTES = 512 * 1024 * 1024
MAX_STRING_BYTES = 64 * 1024 * 1024
MAX_KEY_BYTES = 65_535
MAX_RETAINED_TEXT_BYTES = 16 * 1024 * 1024
MAX_VARIABLE_ARRAY_ITEMS = 2_000_000
MAX_PARSE_STEPS = 4_000_000
MAX_ARRAY_DEPTH = 8
MAX_ALIGNMENT = 1024 * 1024
MAX_PAGE_SIZE = 1000
MAX_SAMPLE_ELEMENTS = 4096
MAX_RAW_BLOCKS = 256
ARRAY_PREVIEW = 8
STRING_PREVIEW_BYTES = 512

TYPE_TABLE_SOURCE = (
    "https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py"
)

# type id: (name, logical elements per storage block, bytes per storage block).
# These are GGML_QUANT_SIZES, not estimates made from labels such as '4 bit'.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}
_REMOVED_TYPES = {4, 5, 31, 32, 33, 36, 37, 38}
_SCALAR_FORMATS = {0: "f", 1: "e", 24: "b", 25: "h", 26: "i", 27: "q", 28: "d"}
_META_TYPES = {
    0: ("UINT8", "B"), 1: ("INT8", "b"),
    2: ("UINT16", "H"), 3: ("INT16", "h"),
    4: ("UINT32", "I"), 5: ("INT32", "i"),
    6: ("FLOAT32", "f"), 7: ("BOOL", "B"),
    8: ("STRING", None), 9: ("ARRAY", None),
    10: ("UINT64", "Q"), 11: ("INT64", "q"),
    12: ("FLOAT64", "d"),
}
_KEY_PATTERN = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*\Z")
_LAYER_PATTERN = re.compile(r"(?:^|\.)blk\.(\d+)\.")


def _integer(value: Any, name: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} exceeds safety limit {maximum}")
    return value


def _json_number(value: Any) -> Any:
    """Preserve non-finite values as labelled strings, keeping strict JSON valid."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    return value


class GGUF:
    """Inspect one local, regular GGUF file; does not combine model shards.

    Parsing errors raise ``ValueError`` and operating-system errors ``OSError``.
    Opening rejects big-endian files explicitly. ``validate`` checks structural
    bounds, not whether a runtime supports the architecture or whether a model's
    output is correct. Methods return independent JSON-serializable objects.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path).expanduser().resolve()
        self._lock = threading.RLock()
        self._file = self.path.open("rb")
        self._metadata: list[dict[str, Any]] = []
        self._meta_by_key: dict[str, dict[str, Any]] = {}
        self._metadata_ranges: dict[str, tuple[int, int, int]] = {}
        self._tensors: list[dict[str, Any]] = []
        self._tensor_by_name: dict[str, dict[str, Any]] = {}
        self._parse_errors: list[dict[str, Any]] = []
        self._parse_warnings: list[dict[str, Any]] = []
        self._steps = 0
        self._retained_text = 0
        self._metadata_preview_only = False
        self.bytes_read = 0
        try:
            info = os.fstat(self._file.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("GGUF input must be a regular seekable file")
            self.size_bytes = info.st_size
            self._signature = self._stat_signature(info)
            self._parse()
            self._check_unchanged()
        except BaseException:
            self._file.close()
            raise

    @staticmethod
    def _stat_signature(info: os.stat_result) -> tuple[int, int, int, int]:
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def _ensure_open(self) -> None:
        if self._file.closed:
            raise ValueError("GGUF reader is closed")

    def _check_unchanged(self) -> None:
        self._ensure_open()
        if self._stat_signature(os.fstat(self._file.fileno())) != self._signature:
            raise ValueError("Model file changed after opening; reopen it before inspection")

    def __enter__(self) -> GGUF:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._file.close()

    def _read(self, size: int, *, directory: bool = True) -> bytes:
        position = self._file.tell()
        end = position + size
        if size < 0 or end > self.size_bytes:
            raise ValueError(f"Truncated GGUF: need {size} bytes at file offset {position}")
        if directory and end > MAX_DIRECTORY_BYTES:
            raise ValueError(f"GGUF directory exceeds safety limit {MAX_DIRECTORY_BYTES} bytes")
        data = self._file.read(size)
        self.bytes_read += len(data)
        if len(data) != size:
            raise ValueError(f"Truncated GGUF while reading file offset {position}")
        return data

    def _skip(self, size: int) -> None:
        destination = self._file.tell() + size
        if size < 0 or destination > self.size_bytes:
            raise ValueError("Truncated GGUF metadata: declared value extends beyond file")
        if destination > MAX_DIRECTORY_BYTES:
            raise ValueError(f"GGUF directory exceeds safety limit {MAX_DIRECTORY_BYTES} bytes")
        self._file.seek(destination)

    def _unpack(self, fmt: str) -> Any:
        return struct.unpack("<" + fmt, self._read(struct.calcsize("<" + fmt)))[0]

    def _step(self) -> None:
        self._steps += 1
        if self._steps > MAX_PARSE_STEPS:
            raise ValueError(f"Metadata parsing exceeds safety limit {MAX_PARSE_STEPS} values")

    def _retain_text(self, size: int) -> None:
        self._retained_text += size
        if self._retained_text > MAX_RETAINED_TEXT_BYTES:
            raise ValueError("Metadata/name text previews exceed retained-memory safety limit")

    def _name(self, what: str, maximum: int, *, ascii_only: bool = False) -> str:
        length = self._unpack("Q")
        if length == 0 or length > maximum:
            raise ValueError(f"Invalid {what} length {length}; allowed range is 1..{maximum}")
        self._retain_text(length)
        data = self._read(length)
        try:
            text = data.decode("ascii" if ascii_only else "utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid text encoding in {what}") from exc
        if "\0" in text:
            raise ValueError(f"NUL byte in {what}")
        return text

    def _string_value(self, keep: bool) -> Any:
        length = self._unpack("Q")
        if length > MAX_STRING_BYTES:
            raise ValueError(f"Metadata string exceeds safety limit {MAX_STRING_BYTES} bytes")
        if not keep:
            self._skip(length)
            if length:
                self._metadata_preview_only = True
            return None
        preview_size = min(length, STRING_PREVIEW_BYTES)
        self._retain_text(preview_size)
        data = self._read(preview_size)
        self._skip(length - preview_size)
        if length <= STRING_PREVIEW_BYTES:
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("Invalid UTF-8 in metadata string") from exc
        self._metadata_preview_only = True
        # A byte-limited prefix can end in the middle of a UTF-8 code point.
        return {"length_bytes": length, "preview": data.decode("utf-8", errors="replace"),
                "truncated": True, "encoding": "utf-8"}

    def _value(self, type_id: int, *, keep: bool = True, depth: int = 0) -> Any:
        self._step()
        if type_id not in _META_TYPES:
            raise ValueError(f"Unknown metadata type {type_id}; cannot safely skip its encoding")
        type_name, fmt = _META_TYPES[type_id]
        if fmt is not None:
            value = self._unpack(fmt)
            if type_id == 7:
                if value not in (0, 1):
                    raise ValueError(f"Invalid GGUF boolean value {value}")
                value = bool(value)
            return _json_number(value) if keep else None
        if type_id == 8:
            return self._string_value(keep)
        if depth >= MAX_ARRAY_DEPTH:
            raise ValueError(f"Metadata array nesting exceeds safety limit {MAX_ARRAY_DEPTH}")
        element_type = self._unpack("I")
        count = self._unpack("Q")
        if element_type not in _META_TYPES:
            raise ValueError(f"Unknown metadata array element type {element_type}")
        element_name, element_fmt = _META_TYPES[element_type]
        preview_count = min(count, ARRAY_PREVIEW) if keep else 0
        preview: list[Any] = []
        if element_fmt is not None:
            width = struct.calcsize("<" + element_fmt)
            # Check total extent before reading even the preview.
            if count * width > self.size_bytes - self._file.tell():
                raise ValueError("Truncated GGUF metadata array")
            for _ in range(preview_count):
                preview.append(self._value(element_type, depth=depth + 1))
            self._skip((count - preview_count) * width)
        else:
            if count > MAX_VARIABLE_ARRAY_ITEMS:
                raise ValueError("Variable-width metadata array exceeds item safety limit")
            minimum_width = 8 if element_type == 8 else 12
            if count * minimum_width > self.size_bytes - self._file.tell():
                raise ValueError("Truncated GGUF variable-width metadata array")
            for index in range(count):
                item = self._value(element_type, keep=index < preview_count, depth=depth + 1)
                if index < preview_count:
                    preview.append(item)
        if count > preview_count:
            self._metadata_preview_only = True
        if not keep:
            return None
        return {"element_type": element_name, "element_type_id": element_type,
                "length": count, "preview": preview, "truncated": count > preview_count}

    def _parse(self) -> None:
        magic = self._read(4)
        if magic == b"FUGG":
            raise ValueError("Big-endian GGUF is not supported by this reader")
        if magic != b"GGUF":
            raise ValueError("Not a GGUF file: invalid magic bytes")
        version_bytes = self._read(4)
        self.version = struct.unpack("<I", version_bytes)[0]
        if self.version not in (2, 3):
            if struct.unpack(">I", version_bytes)[0] in (2, 3):
                raise ValueError("Big-endian GGUF is not supported by this reader")
            raise ValueError(f"Unsupported GGUF version {self.version}; expected little-endian v2 or v3")
        self.endian = "little"
        self.tensor_count = self._unpack("Q")
        self.metadata_count = self._unpack("Q")
        if self.tensor_count > MAX_TENSORS:
            raise ValueError(f"Tensor count exceeds safety limit {MAX_TENSORS}")
        if self.metadata_count > MAX_METADATA_ENTRIES:
            raise ValueError(f"Metadata count exceeds safety limit {MAX_METADATA_ENTRIES}")
        # Even the smallest non-empty key plus an 8-bit value needs 14 bytes;
        # a tensor entry with one dimension and a one-byte name needs 33 bytes.
        if 14 * self.metadata_count + 33 * self.tensor_count > self.size_bytes - 24:
            raise ValueError("Truncated GGUF: directory counts cannot fit in file")
        for _ in range(self.metadata_count):
            key = self._name("metadata key", MAX_KEY_BYTES, ascii_only=True)
            if key in self._meta_by_key:
                raise ValueError(f"Duplicate metadata key: {key}")
            if not _KEY_PATTERN.fullmatch(key):
                self._parse_errors.append({"code": "invalid_metadata_key", "key": key,
                                           "message": "Metadata key is not lower_snake_case segments separated by dots"})
            type_id = self._unpack("I")
            start = self._file.tell()
            value = self._value(type_id)
            self._metadata_ranges[key] = (type_id, start, self._file.tell())
            entry = {"key": key, "type_id": type_id, "type": _META_TYPES[type_id][0], "value": value}
            self._metadata.append(entry)
            self._meta_by_key[key] = entry
        self.metadata_end = self._file.tell()
        alignment_entry = self._meta_by_key.get("general.alignment")
        alignment = 32 if alignment_entry is None else alignment_entry["value"]
        if (isinstance(alignment, bool) or not isinstance(alignment, int)
                or alignment < 8 or alignment % 8 or alignment > MAX_ALIGNMENT):
            raise ValueError(f"Invalid general.alignment {alignment!r}; expected a multiple of 8 up to {MAX_ALIGNMENT}")
        self.alignment = alignment
        if alignment_entry is not None and alignment_entry["type_id"] != 4:
            self._parse_warnings.append({"code": "alignment_metadata_type",
                                         "message": "general.alignment normally uses UINT32"})
        for _ in range(self.tensor_count):
            name = self._name("tensor name", 64)
            if name in self._tensor_by_name:
                raise ValueError(f"Duplicate tensor name: {name}")
            rank = self._unpack("I")
            if rank < 1 or rank > 4:
                raise ValueError(f"Unsupported tensor rank {rank} for {name}; expected 1..4")
            dimensions = [self._unpack("Q") for _ in range(rank)]
            type_id = self._unpack("I")
            offset = self._unpack("Q")
            elements = math.prod(dimensions)
            type_info = GGML_TYPES.get(type_id)
            type_name, block_size, type_size = type_info or (f"UNKNOWN_{type_id}", None, None)
            shape_valid = all(0 < d <= (1 << 63) - 1 for d in dimensions)
            layout_valid = bool(shape_valid and (block_size is None or dimensions[0] % block_size == 0))
            nbytes = elements // block_size * type_size if layout_valid and type_info else None
            item = {
                "name": name, "n_dimensions": rank, "dimensions": dimensions,
                "shape": list(dimensions), "dimension_order": "ggml: dimension 0 is contiguous",
                "type_id": type_id, "type": type_name, "block_size": block_size,
                "type_size": type_size, "n_elements": elements, "nbytes": nbytes,
                "offset": offset, "file_offset": None, "layout_known": type_info is not None,
                "layout_valid": layout_valid, "quantized": block_size > 1 if block_size else None,
            }
            self._tensors.append(item)
            self._tensor_by_name[name] = item
        self.tensor_info_end = self._file.tell()
        self.data_offset = ((self.tensor_info_end + self.alignment - 1) // self.alignment) * self.alignment
        for item in self._tensors:
            item["file_offset"] = self.data_offset + item["offset"]

    def _meta_scalar(self, key: str) -> Any:
        entry = self._meta_by_key.get(key)
        if entry is None or isinstance(entry["value"], (dict, list)):
            return None
        return entry["value"]

    def inspect(self) -> dict[str, Any]:
        """Return a compact manifest; parameter counts refer to stored tensors."""
        with self._lock:
            self._check_unchanged()
            arch = self._meta_scalar("general.architecture")
            arch = arch if isinstance(arch, str) else None
            prefix = arch + "." if arch else ""
            layer_ids: set[int] = set()
            by_type: dict[str, dict[str, Any]] = {}
            block_types: dict[str, int] = {}
            expert_tensors = 0
            known_bytes = 0
            for item in self._tensors:
                name = item["name"]
                match = _LAYER_PATTERN.search(name)
                if match:
                    layer_ids.add(int(match.group(1)))
                bucket = by_type.setdefault(item["type"], {"count": 0, "known_bytes": 0,
                                                           "unknown_size_count": 0,
                                                           "block_size": item["block_size"],
                                                           "type_size": item["type_size"]})
                bucket["count"] += 1
                if item["nbytes"] is None:
                    bucket["unknown_size_count"] += 1
                else:
                    known_bytes += item["nbytes"]
                    bucket["known_bytes"] += item["nbytes"]
                if "_exps." in name or ".experts." in name:
                    expert_tensors += 1
                    category = "moe_ffn"
                elif ".ssm_" in name or ".time_mix_" in name:
                    category = "ssm_or_recurrent"
                elif ".attn_" in name:
                    category = "attention"
                elif ".ffn_" in name:
                    category = "ffn"
                else:
                    category = "other"
                block_types[category] = block_types.get(category, 0) + 1
            n_layers = self._meta_scalar(prefix + "block_count") if arch else None
            layer_source = "metadata"
            if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 0:
                n_layers = len(layer_ids) if layer_ids else None
                layer_source = "observed tensor names" if layer_ids else "unknown"
            experts = self._meta_scalar(prefix + "expert_count") if arch else None
            used = self._meta_scalar(prefix + "expert_used_count") if arch else None
            shared = self._meta_scalar(prefix + "expert_shared_count") if arch else None
            has_experts = isinstance(experts, int) and not isinstance(experts, bool) and experts > 0
            unknown_count = sum(item["nbytes"] is None for item in self._tensors)
            return {
                "path": str(self.path), "format": "GGUF", "version": self.version,
                "endian": self.endian, "size_bytes": self.size_bytes,
                "name": self._meta_scalar("general.name"), "arch": arch,
                "n_layers": n_layers, "n_layers_source": layer_source,
                "observed_layer_count": len(layer_ids), "layer_indices_preview": sorted(layer_ids)[:32],
                "tensor_count": self.tensor_count, "metadata_count": self.metadata_count,
                "stored_elements": sum(item["n_elements"] for item in self._tensors),
                "alignment": self.alignment, "metadata_end": self.metadata_end,
                "tensor_info_end": self.tensor_info_end, "data_offset": self.data_offset,
                "known_tensor_bytes": known_bytes, "unknown_tensor_size_count": unknown_count,
                "data_region_bytes": max(0, self.size_bytes - self.data_offset),
                "tensor_types": by_type, "block_types": block_types,
                "block_types_note": "Tensor counts classified by names; not a reconstructed execution graph.",
                "moe": {"detected": True if has_experts or expert_tensors else None,
                        "expert_count": experts, "expert_used_count": used,
                        "expert_shared_count": shared, "expert_tensor_count": expert_tensors,
                        "note": "Metadata/name evidence only; no runtime router or activation measurement."},
                "split": {key: self._meta_scalar(key) for key in ("split.no", "split.count", "split.tensors.count")},
                "bytes_note": "Known tensor bytes exclude padding/metadata. Unknown or invalid layouts have nbytes=null. Only this file is inspected.",
                "weights_loaded": False, "inference_performed": False,
                "type_table_source": TYPE_TABLE_SOURCE,
                "type_table_checked": "2026-11-26",
            }

    def metadata(self, limit: int = 40) -> dict[str, Any]:
        limit = _integer(limit, "limit", MAX_PAGE_SIZE)
        with self._lock:
            self._check_unchanged()
            return {"total": self.metadata_count, "items": copy.deepcopy(self._metadata[:limit]),
                    "truncated": self.metadata_count > limit,
                    "array_preview_limit": ARRAY_PREVIEW, "string_preview_bytes": STRING_PREVIEW_BYTES}

    def tensors(self, pattern: str = "", offset: int = 0, limit: int = 50) -> dict[str, Any]:
        """Page through tensors; plain patterns are substrings, glob characters opt into glob matching."""
        offset = _integer(offset, "offset")
        limit = _integer(limit, "limit", MAX_PAGE_SIZE)
        if not isinstance(pattern, str) or len(pattern) > 1024:
            raise ValueError("pattern must be a string of at most 1024 characters")
        with self._lock:
            self._check_unchanged()
            is_glob = any(char in pattern for char in "*?[")
            total = 0
            items = []
            for item in self._tensors:
                name = item["name"]
                matched = not pattern or (fnmatch.fnmatchcase(name, pattern) if is_glob else pattern in name)
                if matched:
                    if offset <= total < offset + limit:
                        items.append(copy.deepcopy(item))
                    total += 1
            return {"total": total, "offset": offset, "limit": limit, "items": items,
                    "has_more": offset + len(items) < total}

    def _get_tensor(self, name: str) -> dict[str, Any]:
        if not isinstance(name, str) or name not in self._tensor_by_name:
            raise ValueError(f"Tensor not found: {name!r}")
        return self._tensor_by_name[name]

    def tensor(self, name: str) -> dict[str, Any]:
        with self._lock:
            self._check_unchanged()
            return copy.deepcopy(self._get_tensor(name))

    def read_tensor(self, name: str, start: int = 0, count: int = 16) -> dict[str, Any]:
        """Sample logical elements. Packed types return covering raw storage blocks.

        ``start`` and ``count`` always use logical element indices. A request that
        reaches the tensor's end is clipped; an out-of-range start is an error.
        Packed blocks may contain adjacent elements outside the requested range.
        """
        start = _integer(start, "start")
        count = _integer(count, "count", MAX_SAMPLE_ELEMENTS)
        with self._lock:
            self._check_unchanged()
            item = self._get_tensor(name)
            if item["nbytes"] is None:
                raise ValueError(f"Cannot sample {name}: unknown or invalid tensor storage layout")
            if item["file_offset"] + item["nbytes"] > self.size_bytes:
                raise ValueError(f"Truncated tensor payload for {name}")
            if item["offset"] % self.alignment:
                raise ValueError(f"Cannot sample misaligned tensor {name}")
            if start > item["n_elements"]:
                raise ValueError("start is outside tensor element range")
            actual_count = min(count, item["n_elements"] - start)
            result: dict[str, Any] = {
                "name": name, "type_id": item["type_id"], "type": item["type"],
                "start": start, "count": actual_count, "requested_count": count,
                "truncated": actual_count < count, "n_elements": item["n_elements"],
                "index_unit": "logical elements in GGML storage order", "endian": "little",
            }
            fmt = _SCALAR_FORMATS.get(item["type_id"])
            if fmt is not None or item["type_id"] == 30:
                position = item["file_offset"] + start * item["type_size"]
                self._file.seek(position)
                data = self._read(actual_count * item["type_size"], directory=False)
                if item["type_id"] == 30:
                    values = [struct.unpack("<f", struct.pack("<I", bits[0] << 16))[0]
                              for bits in struct.iter_unpack("<H", data)]
                else:
                    values = [entry[0] for entry in struct.iter_unpack("<" + fmt, data)]
                result.update(mode="decoded", values=[_json_number(v) for v in values], file_offset=position,
                              bytes_read=len(data), nonfinite_encoding="NaN/Infinity/-Infinity strings")
            else:
                block_size, type_size = item["block_size"], item["type_size"]
                first_block = start // block_size
                stop_block = (start + actual_count + block_size - 1) // block_size if actual_count else first_block
                if stop_block - first_block > MAX_RAW_BLOCKS:
                    raise ValueError(f"Raw sample exceeds {MAX_RAW_BLOCKS} storage blocks")
                position = item["file_offset"] + first_block * type_size
                self._file.seek(position)
                data = self._read((stop_block - first_block) * type_size, directory=False)
                blocks = [{"block_index": index, "element_start": index * block_size,
                           "element_count": block_size,
                           "file_offset": item["file_offset"] + index * type_size,
                           "hex": data[(index - first_block) * type_size:(index - first_block + 1) * type_size].hex()}
                          for index in range(first_block, stop_block)]
                result.update(mode="raw_quantized" if item["quantized"] else "raw_encoded",
                              blocks=blocks, block_size=block_size, type_size=type_size,
                              bytes_read=len(data), file_offset=position, dequantized=False,
                              note="Raw complete storage blocks including scales/packed codes; these bytes are not decoded weights.")
            self._check_unchanged()
            return result

    def validate(self) -> dict[str, Any]:
        """Check framing, offsets, alignment, known lengths, overlap and truncation.

        Does not scan all tensor values or all skipped metadata contents. An
        unknown type makes verification incomplete even if no error is found.
        """
        with self._lock:
            self._check_unchanged()
            errors = copy.deepcopy(self._parse_errors)
            warnings = copy.deepcopy(self._parse_warnings)
            if self.data_offset > self.size_bytes:
                errors.append({"code": "truncated_padding", "message": "File ends before aligned tensor-data section"})
            if self._meta_scalar("general.architecture") is None:
                warnings.append({"code": "missing_architecture", "message": "general.architecture is absent or not a scalar"})
            if any(item["quantized"] for item in self._tensors) and "general.quantization_version" not in self._meta_by_key:
                warnings.append({"code": "missing_quantization_version", "message": "Quantized tensors lack general.quantization_version"})
            if self._metadata_preview_only:
                warnings.append({"code": "metadata_preview_only", "message": "Large metadata values were skipped after bounded previews; framing was checked, not every value/UTF-8 byte"})
            intervals = []
            unknown_count = 0
            for item in self._tensors:
                name, position, size = item["name"], item["file_offset"], item["nbytes"]
                if item["offset"] % self.alignment:
                    errors.append({"code": "misaligned_tensor", "tensor": name,
                                   "message": f"Relative offset {item['offset']} is not a multiple of {self.alignment}"})
                if position > self.size_bytes:
                    errors.append({"code": "tensor_out_of_bounds", "tensor": name, "message": "Tensor starts beyond end of file"})
                if not item["layout_valid"]:
                    errors.append({"code": "invalid_tensor_dimensions", "tensor": name,
                                   "message": "Dimensions must be positive int64 values and dimension 0 must be divisible by block_size"})
                if not item["layout_known"]:
                    unknown_count += 1
                    warnings.append({"code": "unknown_tensor_type", "tensor": name,
                                     "type_id": item["type_id"],
                                     "message": "Removed GGML type; size is unknown" if item["type_id"] in _REMOVED_TYPES else "Unknown GGML type; size and end boundary cannot be checked"})
                if size is not None:
                    end = position + size
                    if end > self.size_bytes:
                        errors.append({"code": "truncated_tensor", "tensor": name,
                                       "message": f"Tensor ends at {end}, beyond file size {self.size_bytes}"})
                    intervals.append((position, end, name))
            furthest_end = -1
            furthest_name = None
            for begin, end, name in sorted(intervals):
                if begin < furthest_end:
                    errors.append({"code": "tensor_overlap", "tensor": name, "other_tensor": furthest_name,
                                   "message": "Declared tensor byte ranges overlap"})
                if end > furthest_end:
                    furthest_end, furthest_name = end, name
            if unknown_count:
                warnings.append({"code": "incomplete_overlap_check", "message": "Overlap checks cover only tensors with known byte lengths"})
            return {"ok": not errors, "complete": not errors and unknown_count == 0,
                    "errors": errors, "warnings": warnings,
                    "checked_tensors": self.tensor_count, "unknown_type_count": unknown_count,
                    "size_bytes": self.size_bytes, "data_offset": self.data_offset,
                    "scope": "Structural directory validation, not numerical/model/runtime verification; payload values are not scanned."}

    def metadata_value_ranges(self) -> dict[str, tuple[int, int, int]]:
        """Return GGUF type and absolute start/end of each encoded value."""
        with self._lock:
            self._check_unchanged()
            return self._metadata_ranges.copy()

    def copy_bytes(self, out, start: int, count: int) -> None:
        """Stream an exact byte range to a different, writable destination."""
        if start < 0 or count < 0 or start + count > self.size_bytes:
            raise ValueError("Byte range outside the GGUF file")
        with self._lock:
            self._check_unchanged()
            saved = self._file.tell()
            try:
                self._file.seek(start)
                while count:
                    chunk = self._read(min(1024 * 1024, count), directory=False)
                    out.write(chunk)
                    count -= len(chunk)
            finally:
                self._file.seek(saved)
            self._check_unchanged()

    def tokenizer_fingerprint(self) -> str:
        """Hash raw tokenizer fields, including arrays beyond the preview limits."""
        with self._lock:
            self._check_unchanged()
            saved = self._file.tell()
            digest = hashlib.sha256()
            try:
                for key, (kind, start, end) in sorted(self._metadata_ranges.items()):
                    if not key.startswith("tokenizer."):
                        continue
                    encoded = key.encode("utf-8")
                    digest.update(struct.pack("<Q", len(encoded)))
                    digest.update(encoded)
                    digest.update(struct.pack("<IQ", kind, end - start))
                    self._file.seek(start)
                    remaining = end - start
                    while remaining:
                        chunk = self._read(min(1024 * 1024, remaining), directory=False)
                        digest.update(chunk)
                        remaining -= len(chunk)
            finally:
                self._file.seek(saved)
            self._check_unchanged()
            return digest.hexdigest()

    def fingerprint(self) -> str:
        """Explicitly read every byte in 1 MiB chunks and return SHA-256 hex.

        This may take substantial time for large files. Hashing is never performed
        implicitly by inspection, validation, tensor listing or sampling.
        """
        with self._lock:
            self._check_unchanged()
            saved_position = self._file.tell()
            digest = hashlib.sha256()
            try:
                self._file.seek(0)
                remaining = self.size_bytes
                while remaining:
                    chunk = self._read(min(1024 * 1024, remaining), directory=False)
                    digest.update(chunk)
                    remaining -= len(chunk)
                self._check_unchanged()
                return digest.hexdigest()
            finally:
                self._file.seek(saved_position)
