"""Independently validate and publish only typed multi-context Q3_K plans."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from .expert_weights import _clonefile
from .gate_cycle_export import _q8_k,_code
from .gate_keys import read_gate_states,_trajectory_budget
from .gate_weight_export import _audit_replacements
from .merge import _sha256
from .multi_gate_cycles import KIND,ALGORITHM
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events


def _scale(data,column):
    block=column//256*110;group=column%256//16
    low=(data[block+96+group%8]>>(4 if group>=8 else 0))&15
    high=(data[block+104+group%4]>>(2*(group//4)))&3
    return struct.unpack_from("<e",data,block+108)[0]*((low|(high<<4))-32)


def _close(a,b):
    if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8):
        raise ValueError("Independent objective/product metric differs")


def validate_multi_gate_cycles(recording):
    recording=Path(recording).expanduser().resolve(strict=True)
    if not recording.is_file() or recording.stat().st_size>2*1024**2:raise ValueError("Cycle recording exceeds2 MiB")
    p=json.loads(recording.read_text());ids=p.get("expert_ids",[]);m=p.get("objective_count")
    if (p.get("schema")!=1 or p.get("artifact_kind")!=KIND or p.get("algorithm")!=ALGORITHM or p.get("status")!="completed"
            or p.get("initialization")!="original_source_codes" or p.get("model_written") is not False or p.get("model_processes")!=0
            or any(p.get(k) is not True for k in ("numeric_gates_passed","protected_products_bitwise_unchanged","no_template_truncation","scale_bytes_unchanged","some_code_changed"))
            or not isinstance(ids,list) or not 1<=len(ids)<=4 or any(type(eid) is not int or not 0<=eid<1024 for eid in ids)
            or len(set(ids))!=len(ids) or len(p.get("experts",[]))!=len(ids) or p.get("helper_processes")!=len(ids)
            or type(m) is not int or not 1<=m<=8):raise ValueError("Use a completed typed multi-context plan with nonzero codes and exact CPU products")
    if (type(p.get("max_cycles_per_row")) is not int or not 1<=p["max_cycles_per_row"]<=256
            or type(p.get("templates_per_group")) is not int or not 1<=p["templates_per_group"]<=256
            or type(p.get("weight_l2_penalty")) not in (int,float) or not math.isfinite(p["weight_l2_penalty"]) or not 0<=p["weight_l2_penalty"]<=1):
        raise ValueError("Invalid bounded planner parameters")
    n=2+m;source=Path(p["source"]).resolve(strict=True);target=Path(p["target"]).resolve(strict=True)
    stamps={f:source_stat(f) for f in (recording,source,target)}
    with GGUF(source) as model,GGUF(target) as parent:
        if any(g.version!=3 or g.endian!="little" or g._meta_scalar("general.architecture")!="qwen2moe"
                or g._meta_scalar("debugger.path.schema") is not None or not g.validate()["complete"] or g.size_bytes>16*1024**3
                or any(k.startswith("split.") for k in g.metadata_value_ranges()) for g in (model,parent)):
            raise ValueError("Use complete original-layout Qwen2MoE v3")
        count=model._meta_scalar("qwen2moe.expert_count");used=model._meta_scalar("qwen2moe.expert_used_count")
        tensor=model.tensor(f"blk.{p['block']}.ffn_gate_exps.weight");other=parent.tensor(tensor["name"]);width,hidden=p["width"],p["hidden"]
        if (type(width) is not int or type(hidden) is not int or not 1<=width<=4096 or width%256 or not 1<=hidden<=8192
                or type(count) is not int or not 1<=count<=1024 or type(used) is not int or not 1<=used<=count or any(eid>=count for eid in ids)
                or p["block"]!=model._meta_scalar("qwen2moe.block_count")-1 or p["block"]!=parent._meta_scalar("qwen2moe.block_count")-1
                or tensor["type_id"]!=11 or other["type_id"]!=11 or tensor["dimensions"]!=[width,hidden,count] or other["dimensions"]!=tensor["dimensions"]
                or tensor["nbytes"]%count):raise ValueError("Cycle geometry/type differs from source/target")
        mb=tensor["nbytes"]//count;rb=mb//hidden
    if mb*len(ids)>16*1024**2:raise ValueError("Cycle replacements exceed16 MiB")
    if _sha256(source)!=p["source_sha256"] or _sha256(target)!=p["target_sha256"]:raise ValueError("Source or target changed")

    owned_bytes=0
    def owned(name,fp):
        nonlocal owned_bytes
        raw=Path(name)
        if raw.is_symlink():raise ValueError("Planner artifacts cannot be symlinks")
        file=raw.resolve(strict=True)
        size=file.stat().st_size;owned_bytes+=size
        if owned_bytes>16*1024**2 or file.parent!=recording.parent or size!=fp["bytes"] or _sha256(file)!=fp["sha256"]:
            raise ValueError("Use unchanged owned planner artifacts")
        stamps[file]=source_stat(file)
        return file

    if len(p.get("trace_inputs",[]))!=n or set(p.get("input_artifacts",{}))!={str(recording.parent/f"input-{i}.f32") for i in range(n)}:
        raise ValueError("Use all declared and owned input states")
    encoded=[];control=[];effective=[];bindings=p["trace_inputs"]
    _,trace_stamps=_trajectory_budget([[b["trace"] for b in bindings]],64*1024**2);stamps.update(trace_stamps)
    for index,binding in enumerate(bindings):
        if (binding.get("graph_epoch")!=1 or binding.get("phase")!="prefill" or binding.get("backend") not in ("cpu","metal")
                or binding.get("reference") not in ("source","target") or type(binding.get("weight")) not in (int,float)
                or not math.isfinite(binding["weight"]) or (index<2 and (binding["backend"]!="cpu" or binding["reference"]!="source" or binding["weight"]!=0))
                or (index>=2 and not 0<binding["weight"]<=16)):raise ValueError("Invalid declared objective/protection")
        states,fp,more=read_gate_states(binding["trace"],source,p["block"],width,count,used);stamps.update(more)
        if any(binding.get(k)!=v for k,v in fp.items()) or fp["mode"]!="fixed_prefix" or not states or states[0]["graph_epoch"]!=1 or any(eid not in states[0]["route"] for eid in ids):
            raise ValueError("Source recording binding changed")
        physical={e.get("buffer_backend") for e in iter_events(binding["trace"]) if e.get("name")==f"ffn_norm-{p['block']}" and e.get("graph_epoch")==1}
        if physical!={"CPU" if binding["backend"]=="cpu" else "MTL0"}:raise ValueError("Physical input backend differs")
        file=recording.parent/f"input-{index}.f32";owned(file,p["input_artifacts"][str(file)]);raw=file.read_bytes()
        if len(raw)!=width*4 or raw!=struct.pack(f"<{width}f",*states[0]["norm"]):raise ValueError("Owned input differs from complete source recording")
        norm=struct.unpack(f"<{width}f",raw)
        if binding["backend"]=="cpu":
            data,codes=_q8_k(norm);encoded.append(data.hex());values=[]
            for offset in range(0,len(data),292):
                scale=struct.unpack_from("<f",data,offset)[0];values.extend(scale*v for v in struct.unpack_from("<256b",data,offset+4))
            effective.append(struct.unpack(f"<{width}f",struct.pack(f"<{width}f",*values)))
            if index<2:control.append(codes)
        else:encoded.append(None);effective.append(norm)
    if not any(b["reference"]=="target" for b in bindings[2:]):raise ValueError("Missing target objective")
    weights=[b["weight"] for b in bindings[2:]];regions=[];changed=0;seen=set();max_metric_error=0.
    with source.open("rb") as original_file,target.open("rb") as target_file:
        for expert in p["experts"]:
            eid=expert["expert_id"]
            if (eid not in ids or eid in seen or expert.get("status")!="planned" or expert.get("numeric_gates_passed") is not True
                    or expert.get("input_count")!=n or expert.get("objective_count")!=m or expert.get("products_state_count")!=2*n+m
                    or expert.get("cpu_input_encoded_hex")!=encoded or expert.get("template_truncation")!=0):raise ValueError("Incomplete expert/input binding")
            seen.add(eid)
            request_file=owned(expert["request_file"],expert["request_fingerprint"])
            request=json.loads(request_file.read_text())
            expected_objectives=[{"file":str(recording.parent/f"input-{i}.f32"),"offset_bytes":0,"bytes":width*4,
                                  **{k:b[k] for k in ("backend","reference","weight")}} for i,b in enumerate(bindings[2:],start=2)]
            if (request.get("algorithm")!=ALGORITHM or request.get("width")!=width or request.get("hidden")!=hidden
                    or request.get("source")!={"file":str(source),"offset_bytes":tensor["file_offset"]+eid*mb,"bytes":mb}
                    or request.get("target")!={"file":str(target),"offset_bytes":other["file_offset"]+eid*mb,"bytes":mb}
                    or request.get("objective_inputs")!=expected_objectives
                    or request.get("protected_inputs")!=[{"file":str(recording.parent/f"input-{i}.f32"),"offset_bytes":0,"bytes":width*4} for i in range(2)]
                    or any(request.get(k)!=p[k] for k in ("max_cycles_per_row","templates_per_group","weight_l2_penalty","minimum_objective_decrease"))):
                raise ValueError("Declared objective/reference differs from executed request")
            files={key:owned(expert["artifacts"][key],expert["artifact_fingerprints"][expert["artifacts"][key]]) for key in ("merged","products","templates")}
            payload=files["merged"].read_bytes();raw_products=files["products"].read_bytes();templates=files["templates"].read_bytes()
            if len(payload)!=mb or len(raw_products)!=(2*n+m)*hidden*4 or len(templates)%20 or len(templates)//20!=expert["selected_templates"] or expert["selected_templates"]!=expert["all_nonzero_objective_cycles"]:
                raise ValueError("Incomplete payload/products/templates")
            if expert["selected_templates"]>(width//16)*p["templates_per_group"]:raise ValueError("Selected templates exceed the declared group bound")
            products=struct.unpack(f"<{len(raw_products)//4}f",raw_products)
            if not all(math.isfinite(v) for v in products) or raw_products[:2*hidden*4]!=raw_products[n*hidden*4:(n+2)*hidden*4]:raise ValueError("Protected native product pairs differ")
            for s,b in enumerate(bindings[2:]):
                if b["reference"]=="source" and raw_products[(2*n+s)*hidden*4:(2*n+s+1)*hidden*4]!=raw_products[(2+s)*hidden*4:(3+s)*hidden*4]:
                    raise ValueError("Source-reference product differs from original product")
            unique=set()
            for columns_and_coefficients in struct.iter_unpack("<4I4b",templates):
                columns=columns_and_coefficients[:4];coefficients=columns_and_coefficients[4:]
                if (len(set(columns))!=4 or tuple(sorted(columns))!=columns or columns[-1]>=width or len({col//16 for col in columns})!=1
                        or coefficients[0]<=0 or any(abs(v) not in (1,2) for v in coefficients) or math.gcd(*coefficients)!=1
                        or columns_and_coefficients in unique or any(sum(v*q[col] for col,v in zip(columns,coefficients)) for q in control)):
                    raise ValueError("Invalid primitive protected template")
                unique.add(columns_and_coefficients)
            offset=tensor["file_offset"]+eid*mb;original_file.seek(offset);before=original_file.read(mb)
            target_file.seek(other["file_offset"]+eid*mb);goal=target_file.read(mb)
            if len(before)!=mb or len(goal)!=mb or any(before[i+96:i+110]!=payload[i+96:i+110] or before[i+96:i+110]!=goal[i+96:i+110] for i in range(0,mb,110)):
                raise ValueError("Cycle or target changed original scale bytes")
            local_changed=0
            if any(len(expert[k])!=hidden for k in ("row_objective_original","row_objective_final","row_accepted_objective_gains","cycles_per_row")):
                raise ValueError("Incomplete per-row objective audit")
            if any(type(v) is not int or not 0<=v<=p["max_cycles_per_row"] for v in expert["cycles_per_row"]) or sum(expert["cycles_per_row"])!=expert["accepted_cycles"]:
                raise ValueError("Accepted cycles exceed declared row bounds")
            for row in range(hidden):
                a=before[row*rb:(row+1)*rb];b=payload[row*rb:(row+1)*rb];deltas=[]
                for start in range(0,width,16):
                    group_delta=[_code(b,col)-_code(a,col) for col in range(start,start+16)]
                    if any(sum(d*q[start+j] for j,d in enumerate(group_delta)) for q in control):raise ValueError("Cycle violates protected integer group constraints")
                    local_changed+=sum(d!=0 for d in group_delta)
                    scale=_scale(a,start);deltas.extend((start+j,scale*d) for j,d in enumerate(group_delta) if d)
                error=[products[(2*n+s)*hidden+row]-products[(2+s)*hidden+row] for s in range(m)]
                predicted=[e-math.fsum(value*effective[2+s][col] for col,value in deltas) for s,e in enumerate(error)]
                original_objective=.5*math.fsum(w*e*e for w,e in zip(weights,error))
                final_objective=.5*math.fsum(w*e*e for w,e in zip(weights,predicted))+.5*p["weight_l2_penalty"]*math.fsum(v*v for _,v in deltas)
                _close(original_objective,expert["row_objective_original"][row]);_close(final_objective,expert["row_objective_final"][row])
                _close(original_objective-final_objective,expert["row_accepted_objective_gains"][row])
                if final_objective>original_objective+1e-8:raise ValueError("Independent objective increased")
                max_metric_error=max(max_metric_error,abs(final_objective-expert["row_objective_final"][row]))
            if local_changed!=expert["changed_codes"]:raise ValueError("Code-change count differs")
            changed+=local_changed;regions.append({"expert_id":eid,"offset":offset,"bytes":mb,"artifact":str(files["merged"]),"sha256":_sha256(files["merged"])})
    if seen!=set(ids) or not changed or changed!=p["changed_codes"]:raise ValueError("Empty or incomplete multi-context patch")
    if any(source_stat(file)!=stamp for file,stamp in stamps.items()):raise ValueError("Input changed during independent validation")
    return p,source,sorted(regions,key=lambda r:r["offset"]),stamps,{"integer_groups_checked":hidden*(width//16)*len(ids),"protected_product_pairs_checked":2*hidden*len(ids),"objective_rows_independently_checked":hidden*len(ids),"max_objective_reconstruction_error":max_metric_error}


def export_multi_gate_cycles(recording,output):
    output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    if output.suffix.lower()!=".gguf" or not output.parent.is_dir():raise ValueError("Use a new GGUF output")
    p,source,regions,stamps,checks=validate_multi_gate_cycles(recording)
    if source.stat().st_dev!=output.parent.stat().st_dev:raise ValueError("Use the source filesystem for COW publication")
    free=shutil.disk_usage(output.parent).free
    if free<64*1024**2+3*sum(r["bytes"] for r in regions):raise ValueError("Insufficient COW reserve")
    with TemporaryDirectory(prefix=".multi-gate-cycle-export-",dir=output.parent) as temporary:
        clone=Path(temporary)/"candidate.gguf";_clonefile(source,clone)
        if clone.stat().st_ino==source.stat().st_ino:raise ValueError("Cycle clone is a source hard link")
        os.chmod(clone,clone.stat().st_mode|0o200)
        with clone.open("r+b") as handle:
            for region in regions:handle.seek(region["offset"]);handle.write(Path(region["artifact"]).read_bytes())
            handle.flush();os.fsync(handle.fileno())
        audit=_audit_replacements(source,clone,regions)
        if audit["source_sha256"]!=p["source_sha256"] or any(source_stat(file)!=stamp for file,stamp in stamps.items()):raise ValueError("Source/input changed during publication")
        os.link(clone,output)
    return {"output":str(output),"bytes":output.stat().st_size,"sha256":audit["candidate_sha256"],"source":str(source),"source_sha256":audit["source_sha256"],
        "artifact_kind":KIND,"algorithm":ALGORITHM,"cycle_recording":str(Path(recording).resolve()),"cycle_recording_sha256":_sha256(recording),"initialization":"original_source_codes",
        "block":p["block"],"expert_ids":p["expert_ids"],"objective_count":p["objective_count"],"tensor":f"blk.{p['block']}.ffn_gate_exps.weight","type":"Q3_K",
        "changed_ranges":regions,"changed_codes":p["changed_codes"],"audit":audit,**checks,"protected_products_bitwise_unchanged":True,"scale_bytes_unchanged":True,
        "no_template_truncation":True,"parameter_count_unchanged":True,"adapter_required":False,"storage_method":"Darwin independent COW inode;no full-copy fallback","volume_free_bytes_before":free,
        "scope":"Experimental full original-layout GGUF;exact two CPU inputs only. Multiple product objectives are not proof of native Metal/full answers,generalization,sufficient extraction or lower inference cost."}
