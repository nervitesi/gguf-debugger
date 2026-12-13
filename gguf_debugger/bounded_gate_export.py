"""Publish a typed cycle patch after independent integer/scale/byte validation."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from .expert_weights import _clonefile
from .gate_weight_export import _audit_replacements
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF


from .gate_cycle_export import _q8_k,_code
from .bounded_gate_cycles import load_initial_cycle


def export_bounded_gate_cycles(recording,output):
    recording=Path(recording).expanduser().resolve(strict=True)
    if not recording.is_file() or recording.stat().st_size>2*1024**2:raise ValueError("Cycle recording exceeds2 MiB")
    p=json.loads(recording.read_text());ids=p.get("expert_ids",[])
    if (p.get("schema")!=1 or p.get("artifact_kind")!="bounded_gate_cycles" or p.get("algorithm")!="bounded_four_code_cycles_q3_v2"
            or p.get("status")!="completed" or p.get("model_written") is not False or p.get("model_processes")!=0
            or p.get("numeric_gates_passed") is not True or p.get("protected_products_bitwise_unchanged") is not True
            or p.get("initial_protected_products_bitwise_unchanged") is not True or p.get("initial_integer_constraints_valid") is not True
            or p.get("no_template_truncation") is not True or p.get("some_new_code_changed") is not True
            or p.get("scale_bytes_unchanged") is not True or p.get("some_code_changed") is not True
            or p.get("helper_processes")!=len(ids) or not 1<=len(ids)<=4 or any(type(i) is not int or not 0<=i<1024 for i in ids)
            or len(set(ids))!=len(ids) or len(p.get("experts",[]))!=len(ids)):
        raise ValueError("Use a completed typed cycle plan with verified nonzero codes and exact protected products")
    source=Path(p["source"]).resolve(strict=True);output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    if output.suffix.lower()!=".gguf" or not output.parent.is_dir() or source.stat().st_dev!=output.parent.stat().st_dev:
        raise ValueError("Use a new GGUF on the source filesystem")
    target=Path(p["target"]).resolve(strict=True)
    stamps={file:source_stat(file) for file in (recording,source,target)};regions=[];changed=new_changed=0;checked_products=0
    with GGUF(source) as model:
        if (model.version!=3 or model.endian!="little" or model._meta_scalar("general.architecture")!="qwen2moe"
                or model._meta_scalar("debugger.path.schema") is not None or not model.validate()["complete"]
                or model.size_bytes>16*1024**3 or any(k.startswith("split.") for k in model.metadata_value_ranges())):
            raise ValueError("Use complete original-layout Qwen2MoE v3")
        tensor=model.tensor(f"blk.{p['block']}.ffn_gate_exps.weight");count=model._meta_scalar("qwen2moe.expert_count")
        width,hidden=p["width"],p["hidden"]
        if (type(count) is not int or not 1<=count<=1024 or any(i>=count for i in ids) or p["block"]!=model._meta_scalar("qwen2moe.block_count")-1
                or tensor["type_id"]!=11 or tensor["dimensions"]!=[width,hidden,count] or width%256 or not 1<=width<=4096 or not 1<=hidden<=8192
                or not tensor["nbytes"] or tensor["nbytes"]%count):raise ValueError("Cycle coordinates/type differ from source")
        mb=tensor["nbytes"]//count;rb=mb//hidden
        if mb*len(ids)>16*1024**2:raise ValueError("Cycle replacements exceed16 MiB")
    initial_recording,prior,initial_files,prior_inputs,initial_stamps=load_initial_cycle(p["initial_cycle_recording"],
        source=source,target=target,source_sha=p["source_sha256"],target_sha=p["target_sha256"],block=p["block"],expert_ids=ids,width=width,hidden=hidden,mb=mb)
    if _sha256(initial_recording)!=p["initial_cycle_recording_sha256"] or _sha256(target)!=p["target_sha256"]:
        raise ValueError("Initial recording or target changed")
    stamps.update(initial_stamps)
    encoded=[];control_codes=[]
    if set(p.get("input_artifacts",{}))!={str(recording.parent/f"input-{i}.f32") for i in range(4)}:
        raise ValueError("Use the four owned cycle-planner inputs")
    for index in range(4):
        file=recording.parent/f"input-{index}.f32";fp=p["input_artifacts"][str(file)]
        if file.is_symlink() or file.stat().st_size!=width*4 or fp["bytes"]!=width*4 or _sha256(file)!=fp["sha256"]:
            raise ValueError("Cycle input changed")
        values=struct.unpack(f"<{width}f",file.read_bytes())
        if file.read_bytes()!=prior_inputs[index]:raise ValueError("Continuation input differs from initialization")
        if not all(math.isfinite(v) for v in values):raise ValueError("Nonfinite cycle input")
        if index<3:
            data,codes=_q8_k(values);encoded.append(data.hex())
            if index<2:control_codes.append(codes)
        stamps[file]=source_stat(file)
    seen=set()
    with source.open("rb") as original_file:
        for expert in p["experts"]:
            eid=expert["expert_id"]
            if eid not in ids or eid in seen or expert.get("status")!="planned" or expert.get("numeric_gates_passed") is not True:
                raise ValueError("Incomplete exact cycle experts")
            seen.add(eid)
            if expert.get("cpu_input_encoded_hex")!=encoded:raise ValueError("Independent protected Q8_K encoding differs")
            artifacts={key:Path(expert["artifacts"][key]).resolve(strict=True) for key in ("merged","products","initial","templates")}
            for file in artifacts.values():
                if file.parent!=recording.parent:raise ValueError("Use owned cycle payloads")
                fp=expert["artifact_fingerprints"][str(file)]
                if file.stat().st_size!=fp["bytes"] or _sha256(file)!=fp["sha256"]:raise ValueError("Cycle artifact changed")
                stamps[file]=source_stat(file)
            payload=artifacts["merged"].read_bytes();products=artifacts["products"].read_bytes()
            initial=artifacts["initial"].read_bytes();keys=artifacts["templates"].read_bytes();initial_info=p["initial_payloads"][str(eid)]
            if (len(initial)!=mb or initial!=initial_files[eid].read_bytes() or initial_info["file"]!=str(initial_files[eid])
                    or initial_info["sha256"]!=_sha256(initial_files[eid]) or initial_info["owned_copy"]!=str(artifacts["initial"])):
                raise ValueError("Owned initial matrix differs from verified cycle recording")
            if (expert.get("initial_protected_bit_differences")!=0 or expert.get("initial_integer_constraints_valid") is not True
                    or expert.get("template_truncation")!=0 or len(keys)!=expert["selected_templates"]*20 or len(keys)>2*1024**2):
                raise ValueError("Initial products or bounded template coverage differ")
            unique=set()
            for record in struct.iter_unpack("<4I4b",keys):
                columns,coefficients=record[:4],record[4:]
                if (list(columns)!=sorted(set(columns)) or columns[-1]>=width or columns[0]//16!=columns[-1]//16
                        or any(v not in (-2,-1,1,2) for v in coefficients) or coefficients[0]<=0 or math.gcd(*coefficients)!=1
                        or any(sum(v*q[c] for c,v in zip(columns,coefficients)) for q in control_codes) or record in unique):
                    raise ValueError("Invalid primitive bounded template")
                unique.add(record)
            if len(payload)!=mb or len(products)!=hidden*14*4:raise ValueError("Cycle artifact geometry differs")
            if not products[:2*hidden*4]==products[4*hidden*4:6*hidden*4]==products[8*hidden*4:10*hidden*4] or not all(math.isfinite(v[0]) for v in struct.iter_unpack("<f",products)):
                raise ValueError("Recorded protected products are not bitwise unchanged/finite")
            offset=tensor["file_offset"]+eid*mb;original_file.seek(offset);before=original_file.read(mb)
            if len(before)!=mb or any(before[i+96:i+110]!=payload[i+96:i+110] or before[i+96:i+110]!=initial[i+96:i+110] for i in range(0,mb,110)):
                raise ValueError("Cycle changed original scale bytes")
            local_changed=local_new=local_initial=0
            for row in range(hidden):
                a=before[row*rb:(row+1)*rb];b=payload[row*rb:(row+1)*rb];seed=initial[row*rb:(row+1)*rb]
                for start in range(0,width,16):
                    delta=[_code(b,col)-_code(a,col) for col in range(start,start+16)];local_changed+=sum(d!=0 for d in delta)
                    initial_delta=[_code(seed,col)-_code(a,col) for col in range(start,start+16)];local_initial+=sum(d!=0 for d in initial_delta)
                    local_new+=sum(_code(seed,col)!=_code(b,col) for col in range(start,start+16))
                    if any(sum(d*q[start+j] for j,d in enumerate(initial_delta)) for q in control_codes):
                        raise ValueError("Initial violates the protected integer group constraints")
                    if any(sum(d*q[start+j] for j,d in enumerate(delta)) for q in control_codes):
                        raise ValueError("Cycle violates the protected integer group constraints")
            if local_changed!=expert["changed_codes"] or local_new!=expert["changed_from_initial_codes"] or local_initial!=expert["initial_changed_codes"]:
                raise ValueError("Cycle source/initial code-change count differs")
            checked_products+=4*hidden;changed+=local_changed;new_changed+=local_new
            regions.append({"expert_id":eid,"offset":offset,"bytes":mb,"artifact":str(artifacts["merged"]),"sha256":_sha256(artifacts["merged"])})
    if not changed or changed!=p["changed_codes"] or seen!=set(ids):raise ValueError("Exact cycle patch is empty or incomplete")
    if not new_changed or new_changed!=p["changed_from_initial_codes"]:raise ValueError("Bounded continuation is empty or incomplete")
    regions.sort(key=lambda r:r["offset"]);free_before=shutil.disk_usage(output.parent).free
    if free_before<64*1024**2+3*sum(r["bytes"] for r in regions):raise ValueError("Insufficient COW reserve")
    with TemporaryDirectory(prefix=".bounded-gate-cycle-export-",dir=output.parent) as temporary:
        clone=Path(temporary)/"candidate.gguf";_clonefile(source,clone)
        if clone.stat().st_ino==source.stat().st_ino:raise ValueError("Cycle clone is a source hard link")
        os.chmod(clone,clone.stat().st_mode|0o200)
        with clone.open("r+b") as handle:
            for region in regions:handle.seek(region["offset"]);handle.write(Path(region["artifact"]).read_bytes())
            handle.flush();os.fsync(handle.fileno())
        audit=_audit_replacements(source,clone,regions)
        if audit["source_sha256"]!=p["source_sha256"] or any(source_stat(file)!=stamp for file,stamp in stamps.items()):
            raise ValueError("Source or cycle inputs changed during publication")
        os.link(clone,output)
    return {"output":str(output),"bytes":output.stat().st_size,"sha256":audit["candidate_sha256"],"source":str(source),"source_sha256":audit["source_sha256"],
        "artifact_kind":"bounded_gate_cycles","algorithm":p["algorithm"],"cycle_recording":str(recording),"cycle_recording_sha256":_sha256(recording),
        "initial_cycle_recording":str(initial_recording),"initial_cycle_recording_sha256":p["initial_cycle_recording_sha256"],
        "initial_payloads_verified":True,"initial_protected_products_bitwise_unchanged":True,"initial_integer_constraints_valid":True,
        "changed_from_initial_codes":new_changed,"no_template_truncation":True,
        "block":p["block"],"expert_ids":ids,"tensor":tensor["name"],"type":"Q3_K","changed_ranges":regions,"audit":audit,
        "changed_codes":changed,"integer_groups_checked":2*hidden*(width//16)*len(ids),"protected_product_pairs_checked":checked_products,
        "protected_products_bitwise_unchanged":True,"scale_bytes_unchanged":True,"parameter_count_unchanged":True,"adapter_required":False,
        "storage_method":"Darwin independent COW inode;no full-copy fallback","volume_free_bytes_before":free_before,
        "scope":"Experimental standalone full GGUF. Exact constraints cover only the two declared CPU inputs. Other contexts,Metal,complete answers,generalization,sufficient extraction and efficiency require separate tests."}
