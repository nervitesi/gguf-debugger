"""Persist a fitted sparse readout edit in a separate, reloadable GGUF.

The pinned native helper supplies GGML dequantization/quantization; all other
tensor payloads are copied verbatim. Requantization requires fresh evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from .path_model import _all_tensors, _write
from .provenance import source_stat
from .reader import GGUF

LLAMA_COMMIT = "171527522610996f5f0acf12334e185156ca8f44"
HEAD_TYPES = {0, 1, 8, 30}  # F32, F16, Q8_0, BF16


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""): digest.update(block)
    return digest.hexdigest()


def merge_readout(source, adapter, output, native="gguf-merge-readout", precision="same"):
    """Merge B@A into output.weight; never overwrite an input or destination.

    Only this project's constrained sparse readout adapters are accepted. The
    source base is selected by the caller; hashes record that exact choice.
    """
    if precision not in ("same", "f16", "f32"): raise ValueError("Precision must be same, f16 or f32")
    paths = [Path(p).expanduser().resolve(strict=True) for p in (source, adapter)]
    destination = Path(output).expanduser().absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(f"Destination already exists: {destination}")
    if not destination.parent.is_dir(): raise ValueError("Output directory must exist")
    executable = shutil.which(str(native))
    if not executable: raise ValueError("Build gguf-merge-readout and specify its executable path")
    if not 0 < paths[0].stat().st_size <= 16*1024**3 or not 0 < paths[1].stat().st_size <= 32*1024**2:
        raise ValueError("Source/adapter exceed 16 GiB/32 MiB limits")
    stamps = [source_stat(p) for p in paths]
    hashes = [_sha256(p) for p in paths]
    def unchanged():
        if [source_stat(p) for p in paths] != stamps: raise ValueError("Merge inputs changed during export")
    unchanged()
    with GGUF(paths[0]) as model, GGUF(paths[1]) as edit:
        arch = model._meta_scalar("general.architecture")
        if (model.version != 3 or not model.validate()["complete"] or not isinstance(arch,str) or
                model._meta_scalar("general.type") == "adapter" or
                any(key.startswith(("split.","debugger.merge.")) for key in model.metadata_value_ranges())):
            raise ValueError("Expected a complete single unmerged model GGUF v3")
        if (edit.version != 3 or not edit.validate()["complete"] or edit.tensor_count != 2 or
                edit._meta_scalar("general.type") != "adapter" or edit._meta_scalar("adapter.type") != "lora" or
                edit._meta_scalar("general.architecture") != ("qwen2moe" if arch == "qwen2moe_path" else arch) or
                edit._meta_scalar("debugger.edit.method") != "constrained_readout_v1"):
            raise ValueError("Expected a compatible constrained sparse readout adapter")
        if edit._meta_scalar("debugger.edit.tokenizer_sha256") != model.tokenizer_fingerprint():
            raise ValueError("Readout adapter tokenizer fingerprint differs from source")
        head = model.tensor("output.weight")
        a,b = [edit.tensor("output.weight.lora_"+suffix) for suffix in ("a","b")]
        if len(head["dimensions"]) != 2 or head["type_id"] not in HEAD_TYPES:
            raise ValueError("Separate output.weight must be F32, F16, BF16 or Q8_0")
        width,vocab = head["dimensions"]
        if (len(a["dimensions"]) != 2 or len(b["dimensions"]) != 2 or a["type_id"] != 0 or b["type_id"] != 0 or
                a["dimensions"][0] != width or b["dimensions"][1] != vocab or
                not 1 <= a["dimensions"][1] <= 32 or b["dimensions"][0] != a["dimensions"][1] or
                not 1 <= width <= 4096 or not 1 <= vocab <= 1048576 or
                edit._meta_scalar("adapter.lora.alpha") != a["dimensions"][1]):
            raise ValueError("Incompatible readout matrix shapes or scale")
        type_id = {"same":head["type_id"],"f16":1,"f32":0}[precision]
        size = head["nbytes"] if precision == "same" else width*vocab*(2 if precision == "f16" else 4)
        estimate = model.size_bytes-head["nbytes"]+size+8192
        required = estimate+64*1024**2
        if shutil.disk_usage(destination.parent).free < required:
            raise ValueError(f"Insufficient disk space: need at least {required} bytes including reserve")
        metadata = {"debugger.merge.schema":"1", "debugger.merge.method":"sparse_readout_ba_v1",
                    "debugger.merge.source_sha256":hashes[0], "debugger.merge.adapter_sha256":hashes[1],
                    "debugger.merge.precision":precision,"debugger.merge.llama_cpp_commit":LLAMA_COMMIT,
                    "debugger.merge.scope":"persistent output-weight edit; free-generation validation required"}
        report = {}
        tensors = _all_tensors(model)
        directory = []
        for index,tensor in enumerate(tensors):
            is_head = tensor["name"] == "output.weight"
            entry = dict(tensor,type_id=type_id) if is_head else tensor
            def copy(handle, tensor=tensor, is_head=is_head, final=index==len(tensors)-1):
                if is_head:
                    start = handle.tell(); handle.flush()
                    # No extra whole-head or model-sized temporary file.
                    with tempfile.TemporaryFile() as errors:
                        result = subprocess.run([executable,*map(str,paths),precision],stdout=handle,stderr=errors,timeout=600)
                        errors.seek(0); log = errors.read(1024*1024+1)
                    if result.returncode or len(log)>1024*1024:
                        raise ValueError("Native readout merge failed: "+log[-2000:].decode("utf-8",errors="replace"))
                    try: report.update(json.loads(log.decode().splitlines()[-1]))
                    except (ValueError,IndexError) as error: raise ValueError("Invalid native merge report") from error
                    if (report.get("llama_cpp_commit") != LLAMA_COMMIT or report.get("bytes") != size or
                            report.get("output_type_id") != type_id or handle.tell() != start+size):
                        raise ValueError("Native merge byte count, type or runtime revision differs")
                    handle.seek(start+size)
                else: model.copy_bytes(handle,tensor["file_offset"],tensor["nbytes"])
                if final: unchanged()
            directory.append((entry,entry["dimensions"],size if is_head else entry["nbytes"],copy))
        _write(model,destination,directory,arch,metadata)
    return {"output":str(destination),"bytes":destination.stat().st_size,"sha256":_sha256(destination),
            "source_sha256":hashes[0],"adapter_sha256":hashes[1],"precision":precision,"head":report,
            "requires_validation":["free generation","preservation regressions","CPU and Metal"],
            "scope":"standalone persistent readout edit; same precision byte-copies untouched rows; no general capability claim"}
