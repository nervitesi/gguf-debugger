"""Save explicit rank-one changes to original Qwen2MoE expert gate matrices."""
from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import struct
import sys

from .expert_bundle import _string
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model


def export_gate_lora(source, output, block, keys, deltas, provenance=None):
    """For each selected original expert, persist delta_W = delta * key^T.

    The rank is one per original expert, all other A/B matrices are zero.
    This saves a base+adapter composition, not a standalone model or proof
    of answer correctness. The adapter applies every time its expert routes.
    """
    if type(block) is not int or block < 0:
        raise ValueError("Block must be a non-negative integer")
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not isinstance(keys,dict) or not isinstance(deltas,dict) or not keys or set(keys) != set(deltas):
        raise ValueError("Keys and deltas must select the same nonempty original expert IDs")
    if any(type(i) is not int for i in keys):
        raise ValueError("Original expert IDs must be integers")
    stamp = source_stat(source)
    if not 0 < source.stat().st_size <= 16*1024**3:
        raise ValueError("Source model exceeds the 16 GiB byte bound")
    with GGUF(source) as model:
        if model._meta_scalar("general.architecture") != "qwen2moe":
            raise ValueError("Gate LoRA export requires a full original-layout Qwen2MoE")
        weight = model.tensor(f"blk.{block}.ffn_gate_exps.weight")
        if weight["n_dimensions"] != 3:
            raise ValueError("Expected original three-dimensional expert gates")
        width,hidden,experts = weight["dimensions"]
        if not (1 <= width <= 4096 and 1 <= hidden <= 8192 and 1 <= experts <= 64 and
                model._meta_scalar("qwen2moe.expert_count") == experts and
                (width+hidden)*experts*4 <= 32*1024*1024):
            raise ValueError("Gate LoRA dimensions exceed supported bounds")
        if any(not 0 <= i < experts for i in keys):
            raise ValueError("Original expert ID outside source layout")
        a,b = array("f",[0])*(width*experts),array("f",[0])*(hidden*experts)
        for expert in keys:
            for vector,length in ((keys[expert],width),(deltas[expert],hidden)):
                if (not isinstance(vector,(list,tuple)) or len(vector) != length or
                        any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or abs(v)>16 for v in vector)):
                    raise ValueError("Gate keys/deltas must be complete finite vectors within +/-16")
            a[expert*width:(expert+1)*width] = array("f",keys[expert])
            b[expert*hidden:(expert+1)*hidden] = array("f",deltas[expert])
        if sys.byteorder != "little":a.byteswap();b.byteswap()
        source_hash = _sha256(source)
        metadata = {"general.type":"adapter","general.architecture":"qwen2moe","adapter.type":"lora",
                    "debugger.edit.method":"rank_one_original_expert_gate_v1",
                    "debugger.edit.source_sha256":source_hash,
                    "debugger.edit.original_expert_ids":json.dumps(sorted(keys)),
                    "debugger.edit.provenance":json.dumps(provenance or {},allow_nan=False),
                    "debugger.edit.scope":"experimental expert gate weights; base plus adapter; all uses; evaluate free generation and preservation"}
        if len(metadata["debugger.edit.provenance"].encode()) > 128*1024:
            raise ValueError("Gate LoRA provenance exceeds 128 KiB")
        tensors = [(f"blk.{block}.ffn_gate_exps.weight.lora_a",[width,1,experts],a.tobytes()),
                   (f"blk.{block}.ffn_gate_exps.weight.lora_b",[1,hidden,experts],b.tobytes())]
        with _output_model(output) as handle:
            handle.write(struct.pack("<4sIQQ",b"GGUF",3,2,len(metadata)+1))
            for key,value in metadata.items():handle.write(_string(key)+struct.pack("<I",8)+_string(value))
            handle.write(_string("adapter.lora.alpha")+struct.pack("<If",6,1.0))
            offsets=[];position=0
            for name,shape,raw in tensors:
                position=(position+31)//32*32;offsets.append(position)
                handle.write(_string(name)+struct.pack("<I3QIQ",3,*shape,0,position));position+=len(raw)
            handle.write(bytes((-handle.tell())%32));start=handle.tell()
            for (_,_,raw),offset in zip(tensors,offsets):
                handle.write(bytes(start+offset-handle.tell()));handle.write(raw)
            if source_stat(source) != stamp:raise ValueError("Source model changed during gate LoRA export")
    return {"output":str(output),"bytes":output.stat().st_size,"sha256":_sha256(output),
            "source":str(source),"source_sha256":source_hash,"block":block,"expert_ids":sorted(keys),
            "rank_per_expert":1,"alpha":1,"scope":metadata["debugger.edit.scope"]}
