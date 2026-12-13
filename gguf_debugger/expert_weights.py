"""Persist selected expert-weight scales in an independent copy-on-write GGUF.

This retains the full model. clonefile is required; no full-copy fallback is
attempted when the filesystem cannot share unchanged extents. A native GGML
audit measures the actual decoded weight change before publication.
"""
from __future__ import annotations

from array import array
import ctypes
import errno
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF

LLAMA_COMMIT="171527522610996f5f0acf12334e185156ca8f44"


def _clonefile(source,destination):
    if sys.platform!="darwin":raise NotImplementedError("Copy-on-write export currently requires Darwin clonefile")
    library=ctypes.CDLL(None,use_errno=True)
    clone=library.clonefile
    clone.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_int];clone.restype=ctypes.c_int
    if clone(os.fsencode(source),os.fsencode(destination),0)!=0:
        code=ctypes.get_errno()
        raise OSError(code,"clonefile failed; no full-copy fallback: "+os.strerror(code))


def _scaled(raw,kind,factor):
    if kind==0:
        values=array("f",raw)
        if sys.byteorder!="little":values.byteswap()
        for i,value in enumerate(values):
            new=value*factor
            if not math.isfinite(value) or not math.isfinite(new) or abs(new)>3.4028234663852886e38:
                raise ValueError("Nonfinite or overflowing expert weight")
            values[i]=new
        if sys.byteorder!="little":values.byteswap()
        return values.tobytes()
    data=bytearray(raw)
    # Q3_K's integer codes/scales are kept byte-identical. Only its final FP16
    # super-block scale changes, per ggml-common.h at the pinned revision.
    stride,offset=(110,108) if kind==11 else (2,0)
    for position in range(offset,len(data),stride):
        value=struct.unpack_from("<e",data,position)[0];new=value*factor
        if not math.isfinite(value) or not math.isfinite(new) or abs(new)>65504:
            raise ValueError("Nonfinite or overflowing FP16 expert scale")
        struct.pack_into("<e",data,position,new)
    return bytes(data)


def scale_expert_weights(source,output,block,expert_ids,factor=.5,component="gate",native="gguf-audit-expert-scale"):
    if (type(block) is not int or not 0<=block<256 or component not in ("gate","up","down") or
            not isinstance(expert_ids,(list,tuple)) or not 1<=len(expert_ids)<=64 or
            any(type(v) is not int or v<0 for v in expert_ids) or len(set(expert_ids))!=len(expert_ids) or
            type(factor) not in (int,float) or not math.isfinite(factor) or not 0<factor<=2 or factor==1):
        raise ValueError("Use a valid block, component, distinct expert IDs and finite factor 0..2 excluding 0 and 1")
    if sys.platform!="darwin":raise NotImplementedError("Copy-on-write export currently requires Darwin clonefile")
    source=Path(source).expanduser().resolve(strict=True);destination=Path(output).expanduser().absolute()
    if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
    if not destination.parent.is_dir():raise ValueError("Output directory must exist")
    if source.stat().st_dev!=destination.parent.stat().st_dev:raise OSError(errno.EXDEV,"Copy-on-write export requires the same filesystem")
    executable=shutil.which(str(native))
    if not executable:raise ValueError("Build gguf-audit-expert-scale and specify its executable")
    stamp=source_stat(source)
    with GGUF(source) as model:
        if (model.version!=3 or model.endian!="little" or model._meta_scalar("general.architecture")!="qwen2moe" or
                model._meta_scalar("debugger.path.schema") is not None or
                any(k.startswith("split.") for k in model.metadata_value_ranges()) or not model.validate()["complete"]):
            raise ValueError("Expected a complete single original-layout Qwen2MoE GGUF v3")
        count=model._meta_scalar("qwen2moe.expert_count")
        layers=model._meta_scalar("qwen2moe.block_count")
        if type(layers) is not int or not 1<=layers<=256 or block>=layers:raise ValueError("Block outside Qwen2MoE model")
        if type(count) is not int or not 1<=count<=1024 or any(v>=count for v in expert_ids):raise ValueError("Expert ID outside model")
        tensor=model.tensor(f"blk.{block}.ffn_{component}_exps.weight")
        if (tensor["type_id"] not in (0,1,11) or tensor["n_dimensions"]!=3 or tensor["dimensions"][2]!=count or
                tensor["nbytes"] is None or tensor["nbytes"]%count or model.size_bytes>16*1024**3):
            raise ValueError("Expert weights must be F32, F16 or Q3_K in supported 3D original layout")
        matrix_bytes=tensor["nbytes"]//count
        changed_bound=matrix_bytes*len(expert_ids)
        if matrix_bytes>64*1024**2 or changed_bound>128*1024**2:raise ValueError("Selected expert payload exceeds the bounded export")
        free_before=shutil.disk_usage(destination.parent).free
        if free_before<64*1024**2+2*changed_bound:raise ValueError("Insufficient disk for modified extents and reserve")
        source_hash=_sha256(source)
        if source_stat(source)!=stamp:raise ValueError("Source changed before cloning")
        ranges=[{"expert_id":v,"offset":tensor["file_offset"]+v*matrix_bytes,"bytes":matrix_bytes} for v in sorted(expert_ids)]
        with tempfile.TemporaryDirectory(prefix=".expert-scale-",dir=destination.parent) as directory:
            temporary=Path(directory)/"candidate.gguf"
            _clonefile(source,temporary)
            if temporary.stat().st_ino==source.stat().st_ino:raise ValueError("Clone is a hard link to source")
            os.chmod(temporary,temporary.stat().st_mode|0o200)
            with source.open("rb") as original,temporary.open("r+b") as changed:
                for region in ranges:
                    original.seek(region["offset"]);raw=original.read(region["bytes"])
                    if len(raw)!=region["bytes"]:raise ValueError("Truncated expert matrix")
                    changed.seek(region["offset"]);changed.write(_scaled(raw,tensor["type_id"],factor))
                changed.flush();os.fsync(changed.fileno())
            with GGUF(temporary) as candidate:
                if candidate.size_bytes!=model.size_bytes or not candidate.validate()["complete"]:raise ValueError("Invalid cloned GGUF")
            result=subprocess.run([executable,str(source),str(temporary),tensor["name"],str(factor),*map(str,sorted(expert_ids))],
                                  capture_output=True,text=True,timeout=300)
            if result.returncode:raise ValueError("Native weight audit failed: "+result.stderr[-2000:])
            audit=json.loads(result.stdout)
            if audit.get("llama_cpp_commit")!=LLAMA_COMMIT or audit.get("expert_ids")!=sorted(expert_ids):raise ValueError("Weight audit revision or selection differs")
            largest=audit["max_abs_original_weight"]
            relative=audit["max_abs_scale_error"]/largest if largest else 0.
            if not math.isfinite(relative) or relative>.01:raise ValueError("Decoded scale error exceeds 1% of the largest original weight")
            audit.update(max_abs_error_over_largest_original_weight=relative,validation_limit=.01)
            if source_stat(source)!=stamp or _sha256(source)!=source_hash:raise ValueError("Original source changed during export")
            candidate_hash=_sha256(temporary)
            if candidate_hash==source_hash:raise ValueError("No selected expert weight changed")
            os.link(temporary,destination)  # Atomic, without replacing an existing destination.
    free_after=shutil.disk_usage(destination.parent).free
    return {"output":str(destination),"bytes":destination.stat().st_size,"sha256":candidate_hash,
            "source":str(source),"source_sha256":source_hash,"tensor":tensor["name"],"expert_ids":sorted(expert_ids),
            "factor":factor,"changed_ranges":ranges,"storage_method":"Darwin clonefile; independent inode, shared unchanged extents",
            "volume_free_bytes_before":free_before,"volume_free_bytes_after":free_after,
            "volume_free_delta_bytes":free_before-free_after,"disk_delta_scope":"volume measurement includes other activity; logical size is unchanged",
            "audit":audit,"requires_validation":["free generation","preservation","CPU and Metal","unobserved execution"],
            "scope":"standalone full-model GGUF with selected static expert weights changed for every use; no parameter-count, inference-memory or general-quality improvement claim"}
