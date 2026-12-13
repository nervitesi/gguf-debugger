"""Refit expert activation keys while keeping a measured gate delta fixed."""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import struct

from .editing import _solve
from .expert_lora import export_gate_lora
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF
from .traces import _read_activation, iter_events

MAX_TRACE_ROLES=72
MAX_TRAJECTORY_BYTES=64*1024**2
MAX_CAPTURED_STATES=1024


def _trajectory_budget(groups,limit):
    paths={Path(p).expanduser().resolve(strict=True) for group in groups for p in group}
    stamps={};total=0
    for path in paths:
        sidecar=Path(str(path)+".data.bin")
        if sidecar.is_symlink():raise ValueError("Gate trajectory sidecars cannot be symlinks")
        for file in (path,sidecar):
            if not file.is_file():raise ValueError("Use complete trajectory and sidecar files")
            total+=file.stat().st_size;stamps[file]=source_stat(file)
            if total>limit:raise ValueError("Gate trajectories exceed the aggregate input byte budget")
    return {"unique_traces":len(paths),"unique_files":len(stamps),"input_bytes":total},stamps


def read_gate_states(trace, source, block, width, expert_count, used):
    """Read complete single-row normalized inputs and actual original route IDs."""
    path=Path(trace).expanduser().resolve(strict=True)
    sidecar=Path(str(path)+".data.bin")
    if sidecar.is_symlink():raise ValueError("Gate trajectory sidecars cannot be symlinks")
    stamps={p:source_stat(p) for p in (path,sidecar)}
    events=iter_events(path,max_scan_bytes=64*1024*1024);run=next(events,{})
    files=run.get("source_files",[])
    if (run.get("event")!="run" or run.get("architecture")!="qwen2moe" or len(files)!=1 or
            Path(files[0]["path"]).resolve()!=source or files[0].get("stat")!=source_stat(source) or
            run.get("adapter_files") or run.get("interactive") or run.get("tensor_data_byte_order") not in ("little","big")):
        raise ValueError("Use completed unadapted original Qwen2MoE trajectories from the unchanged source model")
    selected={};summary=None;tokens=[]
    names={f"ffn_norm-{block}":("norm",width,"f32"),f"ffn_moe_topk-{block}":("route",used,"i32")}
    for index,row in enumerate(events,start=1):
        if row.get("event") in ("debug_edit","debug_edit_skipped","error"):
            raise ValueError("Edited or failed recordings are not gate key fitting data")
        if row.get("event")=="token":
            if row.get("selection")=="forced":raise ValueError("Interactive forced-token recordings are unsupported")
            tokens.append({"token_id":row["token_id"],"is_eog":row.get("is_eog",False)})
        if row.get("event")=="summary":summary=row
        if row.get("event")!="tensor" or row.get("name") not in names:continue
        kind,count,dtype=names[row["name"]]
        if (row.get("run_id")!=run["run_id"] or row.get("phase") not in ("prefill","decode") or
                type(row.get("graph_epoch")) is not int or row["graph_epoch"]<1 or
                row.get("shape")!=[count,1,1,1] or row.get("dtype")!=dtype or row.get("capture_partial") or
                row.get("captured_bytes")!=count*4 or row.get("capture_layout")!="ggml_logical_axis_0_fastest" or
                type(row.get("token_position_end_exclusive")) is not int):
            raise ValueError("Complete single-row normalized F32 inputs and I32 routes are required")
        key=(row["graph_epoch"],row["phase"],row["token_position_end_exclusive"]-1)
        entry=selected.setdefault(key,{})
        if kind in entry:raise ValueError("Duplicate gate trajectory snapshots")
        values=_read_activation(path,index,row,run["tensor_data_byte_order"],0,count)["values"]
        if kind=="norm" and not all(type(v) in (int,float) and math.isfinite(v) for v in values):
            raise ValueError("Gate key activations must be finite")
        if kind=="route" and (any(type(v) is not int or not 0<=v<expert_count for v in values) or len(set(values))!=used):
            raise ValueError("Gate route IDs must select distinct original experts")
        entry[kind]=values
    if not summary or summary.get("status")!="completed" or not selected:
        raise ValueError("Gate trajectory must finish with complete captured states")
    if path.stat().st_size>64*1024*1024 or len(selected)>128 or any(set(e)!={"norm","route"} for e in selected.values()):
        raise ValueError("Gate trajectory is incomplete or exceeds 128 states / 64 MiB")
    ordered=sorted(selected)
    positions=list(range(run["prompt_token_count"]-1,run["prompt_token_count"]-1+len(ordered)))
    if ([key[2] for key in ordered]!=positions or [key[1] for key in ordered]!=["prefill"]+["decode"]*(len(ordered)-1)):
        raise ValueError("Gate trajectory positions do not form one complete prefix")
    replay=run.get("replay_token_ids",[])
    if run["n_predict"]==0:
        expected=1+len(replay)
    elif summary.get("stop_reason")=="eog" and tokens and tokens[-1]["is_eog"]:
        expected=len(tokens)
    elif summary.get("stop_reason")=="token_limit" and len(tokens)==run["n_predict"]:
        expected=len(tokens)
    else:raise ValueError("Unsupported incomplete gate trajectory termination")
    if len(ordered)!=expected:raise ValueError("Some computed gate trajectory states were not captured")
    if any(source_stat(p)!=stamp for p,stamp in stamps.items()):raise ValueError("Gate trajectory changed while reading")
    states=[{"trace":str(path),"run_id":run["run_id"],"graph_epoch":key[0],"phase":key[1],
             "input_position":key[2],**selected[key]} for key in ordered]
    fingerprint={"trace":str(path),"trace_sha256":_sha256(path),"sidecar_sha256":_sha256(sidecar),
                 "run_id":run["run_id"],"gpu_layers":run["gpu_layers_requested"],"states":len(states),
                 "mode":"fixed_prefix" if run["n_predict"]==0 else "free_generation",
                 "stop_reason":summary.get("stop_reason")}
    return states,fingerprint,stamps


def fit_gate_keys(source, adapter_file, output, block, edit_traces, preserve_traces,
                  preserve_decode_traces=(), ridge_grid=(1e-6,1e-8,1e-10), tolerance=1e-5,
                  max_input_bytes=MAX_TRAJECTORY_BYTES,max_captured_states=MAX_CAPTURED_STATES):
    """Keep B bit-identical; fit each A to retain edit-prefill effects and zero protected routed states.

    Protected data are supplied by the caller, never inferred to be correct.
    No holdout data belong here. Whole-answer validation remains separate.
    """
    if type(block) is not int or block<0:raise ValueError("Block must be a non-negative integer")
    groups=[tuple(edit_traces),tuple(preserve_traces),tuple(preserve_decode_traces)]
    if not groups[0] or not (groups[1] or groups[2]) or sum(map(len,groups))>MAX_TRACE_ROLES:
        raise ValueError("Supply edit-prefill and protected trajectories, at most 72 roles in total")
    if (type(max_input_bytes) is not int or not 1024<=max_input_bytes<=MAX_TRAJECTORY_BYTES
            or type(max_captured_states) is not int or not 1<=max_captured_states<=MAX_CAPTURED_STATES):
        raise ValueError("Use an aggregate byte budget in 1 KiB..64 MiB and 1..1024 unique captured states")
    budget,trace_stamps=_trajectory_budget(groups,max_input_bytes)
    if (not isinstance(ridge_grid,(list,tuple)) or not 1<=len(ridge_grid)<=4 or
            any(type(v) not in (int,float) or not math.isfinite(v) or not 1e-10<=v<=.1 for v in ridge_grid) or
            type(tolerance) not in (int,float) or not math.isfinite(tolerance) or not 1e-7<=tolerance<=.01):
        raise ValueError("Use <=4 finite ridge values in 1e-10..0.1 and tolerance 1e-7..0.01")
    source,adapter_file=(Path(p).expanduser().resolve(strict=True) for p in (source,adapter_file))
    if not 0<source.stat().st_size<=16*1024**3 or not 0<adapter_file.stat().st_size<=32*1024**2:
        raise ValueError("Gate key source/adapter exceed 16 GiB / 32 MiB")
    output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    stamps={**trace_stamps,**{p:source_stat(p) for p in (source,adapter_file)}}
    with GGUF(source) as base,GGUF(adapter_file) as adapter:
        if (base._meta_scalar("general.architecture")!="qwen2moe" or block!=base._meta_scalar("qwen2moe.block_count")-1 or
                adapter._meta_scalar("general.architecture")!="qwen2moe" or adapter.tensor_count!=2 or
                adapter._meta_scalar("debugger.edit.method")!="rank_one_original_expert_gate_v1" or
                adapter._meta_scalar("adapter.lora.alpha")!=1):
            raise ValueError("Key refitting requires final-block original Qwen2MoE and this project's rank-one gate adapter")
        weight=base.tensor(f"blk.{block}.ffn_gate_exps.weight");width,hidden,count=weight["dimensions"]
        used=base._meta_scalar("qwen2moe.expert_used_count")
        if not (1<=width<=4096 and 1<=hidden<=8192 and 1<=count<=64 and type(used) is int and 1<=used<=count
                and base._meta_scalar("qwen2moe.expert_count")==count):raise ValueError("Unsupported gate key dimensions")
        original={};raw_b=None
        for part,shape in (("a",[width,1,count]),("b",[1,hidden,count])):
            row=adapter.tensor(f"blk.{block}.ffn_gate_exps.weight.lora_{part}")
            if row["type_id"]!=0 or row["dimensions"]!=shape or row["nbytes"]>32*1024*1024:
                raise ValueError("Invalid original-ID rank-one gate adapter layout")
            with adapter_file.open("rb") as handle:
                handle.seek(row["file_offset"]);raw=handle.read(row["nbytes"])
            values=list(struct.unpack(f"<{len(raw)//4}f",raw))
            if not all(math.isfinite(v) for v in values):raise ValueError("Nonfinite gate adapter weights")
            original[part]=values
            if part=="b":raw_b=raw
        ids=json.loads(adapter._meta_scalar("debugger.edit.original_expert_ids"))
        if (not isinstance(ids,list) or not ids or len(set(ids))!=len(ids) or
                any(type(e) is not int or not 0<=e<count for e in ids)):
            raise ValueError("Invalid original gate expert identity metadata")
        for part,size in (("a",width),("b",hidden)):
            for e in range(count):
                if e not in ids and any(original[part][e*size:(e+1)*size]):
                    raise ValueError("Unselected adapter experts must be zero")
        source_hash=_sha256(source)
        if adapter._meta_scalar("debugger.edit.source_sha256")!=source_hash:
            raise ValueError("Gate adapter was fitted to a different source model")
    report={"status":"constraints_not_met","source":str(source),"source_sha256":source_hash,
            "source_adapter":str(adapter_file),"source_adapter_sha256":_sha256(adapter_file),"block":block,
            "expert_ids":ids,"ridge_grid":list(ridge_grid),"tolerance":tolerance,
            "resource_budget":{**budget,"trace_roles":sum(map(len,groups)),"max_trace_roles":MAX_TRACE_ROLES,
                               "max_input_bytes":max_input_bytes,"max_unique_captured_states":max_captured_states,
                               "unique_captured_states":0,"max_distinct_constraints_per_expert":256},
            "trace_inputs":[],"experts":{},"scope":"activation-key refit; B frozen; protected supplied trajectories only; full free-generation validation required"}
    all_states=[];cache={}
    for role,traces in zip(("edit_prefill","preserve","preserve_decode"),groups):
        for trace in traces:
            path=Path(trace).expanduser().resolve(strict=True)
            if path not in cache:
                states,fingerprint,more_stamps=read_gate_states(path,source,block,width,count,used)
                if any(stamps[p]!=stamp for p,stamp in more_stamps.items()):raise ValueError("Gate key fitting inputs changed after resource preflight")
                report["resource_budget"]["unique_captured_states"]+=len(states)
                if report["resource_budget"]["unique_captured_states"]>max_captured_states:
                    raise ValueError("Gate trajectories exceed the aggregate captured-state budget")
                cache[path]=(states,fingerprint)
            states,fingerprint=cache[path];report["trace_inputs"].append({**fingerprint,"role":role})
            for state in states:
                if role=="edit_prefill" and state["phase"]!="prefill":continue
                if role=="preserve_decode" and state["phase"]!="decode":continue
                all_states.append({**state,"role":role})
    if not any(s["role"]!="edit_prefill" for s in all_states):
        raise ValueError("No protected rows were selected from the supplied trajectories")
    keys={};deltas={}
    for expert in ids:
        old=original["a"][expert*width:(expert+1)*width]
        relevant=[s for s in all_states if expert in s["route"]]
        if not any(s["role"]=="edit_prefill" for s in relevant):
            raise ValueError(f"Selected expert {expert} is absent from all edit-prefill states")
        unique={};constraints=[]
        for state in relevant:
            values=state["norm"];raw=struct.pack(f"<{width}f",*values)
            desired=math.fsum(a*b for a,b in zip(old,values)) if state["role"]=="edit_prefill" else 0.0
            if raw in unique:
                if abs(unique[raw]-desired)>tolerance:raise ValueError("Conflicting edit/protected constraints at an identical activation")
                continue
            unique[raw]=desired
            norm=math.sqrt(math.fsum(v*v for v in values))
            if norm<=1e-12:raise ValueError("Zero normalized gate activation")
            constraints.append((state,desired,norm,[v/norm for v in values]))
        if len(constraints)>256:raise ValueError("Gate key fitting exceeds 256 distinct constraints per expert")
        gram=[[math.fsum(a*b for a,b in zip(s[3],t[3])) for t in constraints] for s in constraints]
        trials=[];selected=None
        for ridge in ridge_grid:
            matrix=[list(row) for row in gram]
            for i in range(len(matrix)):matrix[i][i]+=ridge
            coefficients=_solve(matrix,[s[1]/s[2] for s in constraints])
            key=list(array("f",(math.fsum(c*s[3][d] for c,s in zip(coefficients,constraints)) for d in range(width))))
            responses=[];edit_error=preserve_error=0.0
            for state in relevant:
                desired=math.fsum(a*b for a,b in zip(old,state["norm"])) if state["role"]=="edit_prefill" else 0.0
                actual=math.fsum(a*b for a,b in zip(key,state["norm"]))
                if state["role"]=="edit_prefill":edit_error=max(edit_error,abs(actual-desired))
                else:preserve_error=max(preserve_error,abs(actual))
                responses.append({k:state[k] for k in ("trace","graph_epoch","phase","input_position","role")}|
                                 {"desired":desired,"actual_f32_key_dot":actual})
            maximum=max(abs(v) for v in key)
            passed=edit_error<=tolerance and preserve_error<=tolerance and maximum<=16
            trials.append({"ridge":ridge,"edit_max_abs_error":edit_error,"preserve_max_abs_response":preserve_error,
                           "key_max_abs":maximum,"passed":passed})
            if passed:selected=(key,responses,ridge);break
        report["experts"][str(expert)]={"distinct_constraints":len(constraints),"routed_states":len(relevant),
            "edit_states":sum(s["role"]=="edit_prefill" for s in relevant),"ridge_trials":trials}
        if selected:
            keys[expert]=selected[0];deltas[expert]=original["b"][expert*hidden:(expert+1)*hidden]
            report["experts"][str(expert)].update(selected_ridge=selected[2],responses=selected[1])
    if any(source_stat(p)!=stamp for p,stamp in stamps.items()):raise ValueError("Gate key fitting inputs changed during fitting")
    if len(keys)!=len(ids):return report
    # The F32 round trip preserves every selected B value; unselected slots are
    # zero. Reject unusual noncanonical zero payloads before any publication.
    frozen_b=[0.0]*(hidden*count)
    for expert,values in deltas.items():frozen_b[expert*hidden:(expert+1)*hidden]=values
    if struct.pack(f"<{len(frozen_b)}f",*frozen_b)!=raw_b:raise ValueError("Cannot preserve gate B payload exactly")
    report["export"]=export_gate_lora(source,output,block,keys,deltas,
        {"method":"protected_trajectory_key_refit_v1","source_adapter_sha256":report["source_adapter_sha256"],
         "frozen_b_sha256":hashlib.sha256(raw_b).hexdigest(),"ridge_grid":list(ridge_grid),"tolerance":tolerance,
         "trace_inputs":report["trace_inputs"]})
    with GGUF(output) as result:
        row=result.tensor(f"blk.{block}.ffn_gate_exps.weight.lora_b")
    with output.open("rb") as handle:handle.seek(row["file_offset"]);saved_b=handle.read(row["nbytes"])
    if saved_b!=raw_b:raise RuntimeError("Published gate B differs from the frozen source")
    report.update(status="experimental",b_bitwise_unchanged=True,frozen_b_sha256=hashlib.sha256(raw_b).hexdigest())
    return report
