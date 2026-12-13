"""Continue a verified gate-code plan with bounded weighted integer cycles."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import time

from .gate_keys import _trajectory_budget,read_gate_states
from .log_storage import bound_log_storage
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events


def load_initial_cycle(recording,*,source,target,source_sha,target_sha,block,expert_ids,width,hidden,mb):
    """Bind immutable v1 inputs/payloads;native and exporter verify their math."""
    recording=Path(recording).expanduser().resolve(strict=True)
    if not recording.is_file() or recording.stat().st_size>2*1024**2:raise ValueError("Initial cycle JSON exceeds2 MiB")
    stamps={recording:source_stat(recording)};prior=json.loads(recording.read_text())
    if (prior.get("artifact_kind")!="exact_gate_cycles" or prior.get("algorithm")!="balanced_four_code_cycles_q3_v1"
            or prior.get("status")!="completed" or prior.get("numeric_gates_passed") is not True
            or prior.get("protected_products_bitwise_unchanged") is not True or prior.get("scale_bytes_unchanged") is not True
            or prior.get("source")!=str(source) or prior.get("target")!=str(target) or prior.get("source_sha256")!=source_sha or prior.get("target_sha256")!=target_sha
            or prior.get("block")!=block or prior.get("expert_ids")!=list(expert_ids) or prior.get("width")!=width or prior.get("hidden")!=hidden
            or len(prior.get("experts",[]))!=len(expert_ids)):
        raise ValueError("Use a completed matching original-source v1 cycle initialization")
    payloads={};inputs=[]
    for eid,item in zip(expert_ids,prior["experts"]):
        file=Path(item["artifacts"]["merged"]).resolve(strict=True)
        if (item.get("expert_id")!=eid or item.get("numeric_gates_passed") is not True or file.parent!=recording.parent
                or file.stat().st_size!=mb):raise ValueError("Use owned matching initial matrices")
        fp=item["artifact_fingerprints"][str(file)]
        if fp["bytes"]!=mb or _sha256(file)!=fp["sha256"]:raise ValueError("Initial cycle matrix changed")
        stamps[file]=source_stat(file);payloads[eid]=file
    if set(prior.get("input_artifacts",{}))!={str(recording.parent/f"input-{i}.f32") for i in range(4)}:
        raise ValueError("Initial cycle inputs are not owned")
    for index in range(4):
        file=recording.parent/f"input-{index}.f32";fp=prior["input_artifacts"][str(file)]
        if file.is_symlink() or file.stat().st_size!=width*4 or fp["bytes"]!=width*4 or _sha256(file)!=fp["sha256"]:
            raise ValueError("Initial cycle input changed")
        stamps[file]=source_stat(file);inputs.append(file.read_bytes())
    return recording,prior,payloads,inputs,stamps


def plan_bounded_gate_cycles(source,target,initial_cycle_recording,protected_traces,edit_traces,work,native,*,block,expert_ids,
                     max_cycles_per_row=256,templates_per_group=256,weight_l2_penalty=.0001):
    if (type(block) is not int or not 0<=block<256 or not isinstance(expert_ids,(list,tuple)) or not 1<=len(expert_ids)<=4
            or any(type(i) is not int or not 0<=i<1024 for i in expert_ids) or len(set(expert_ids))!=len(expert_ids)
            or type(max_cycles_per_row) is not int or not 1<=max_cycles_per_row<=256
            or type(templates_per_group) is not int or not 1<=templates_per_group<=256
            or type(weight_l2_penalty) not in (int,float) or not math.isfinite(weight_l2_penalty) or not 0<=weight_l2_penalty<=1):
        raise ValueError("Invalid bounded cycle geometry/parameters")
    if len(protected_traces)!=2 or len(edit_traces)!=2:raise ValueError("Supply exactly two protected CPU and CPU/Metal edit traces")
    paths=[Path(p).expanduser().resolve(strict=True) for p in [*protected_traces,*edit_traces]]
    if len(set(paths))!=4:raise ValueError("Use four distinct source recordings")
    budget,stamps=_trajectory_budget([paths],64*1024**2)
    source=Path(source).expanduser().resolve(strict=True);target=Path(target).expanduser().resolve(strict=True)
    for p in (source,target):stamps[p]=source_stat(p)
    with GGUF(source) as model,GGUF(target) as parent:
        if any(g.version!=3 or g.endian!="little" or g._meta_scalar("general.architecture")!="qwen2moe"
                or g._meta_scalar("debugger.path.schema") is not None or not g.validate()["complete"]
                or g.size_bytes>16*1024**3 or any(k.startswith("split.") for k in g.metadata_value_ranges()) for g in (model,parent)):
            raise ValueError("Use complete original-layout Qwen2MoE v3 source and target")
        count=model._meta_scalar("qwen2moe.expert_count");used=model._meta_scalar("qwen2moe.expert_used_count")
        tensor=model.tensor(f"blk.{block}.ffn_gate_exps.weight");other=parent.tensor(tensor["name"])
        width,hidden=tensor["dimensions"][:2]
        if (block!=model._meta_scalar("qwen2moe.block_count")-1 or block!=parent._meta_scalar("qwen2moe.block_count")-1
                or type(count) is not int or not 1<=count<=1024 or type(used) is not int or not 1<=used<=count
                or any(i>=count for i in expert_ids) or tensor["type_id"]!=11 or other["type_id"]!=11
                or tensor["dimensions"]!=[width,hidden,count] or other["dimensions"]!=tensor["dimensions"]
                or parent._meta_scalar("qwen2moe.expert_count")!=count
                or width>4096 or width%256 or hidden>8192 or not tensor["nbytes"] or tensor["nbytes"]%count):
            raise ValueError("Use same-layout final Q3_K gates and original expert IDs")
        mb=tensor["nbytes"]//count
        if mb>8*1024**2 or 2*mb*len(expert_ids)+hidden*14*4*len(expert_ids)+len(expert_ids)*(width//16)*templates_per_group*20+1024**2>16*1024**2:
            raise ValueError("Cycle artifacts exceed16 MiB")
    state_records=[];states=[]
    for index,path in enumerate(paths):
        recorded,fp,more=read_gate_states(path,source,block,width,count,used);stamps.update(more)
        if len(recorded)!=1 or recorded[0]["phase"]!="prefill" or fp["mode"]!="fixed_prefix":
            raise ValueError("Use complete single-prefill recordings without replay tokens")
        expected="MTL0" if index==3 else "CPU"
        physical={e.get("buffer_backend") for e in iter_events(path) if e.get("name")==f"ffn_norm-{block}"}
        if physical!={expected}:raise ValueError("Expected protected CPU,protected CPU,edit CPU,edit Metal in that order")
        if any(e not in recorded[0]["route"] for e in expert_ids):raise ValueError("Selected original experts must be routed in each supplied context")
        state_records.append({**fp,"role":"protect" if index<2 else "edit","backend":"metal" if index==3 else "cpu",
            "original_route_ids":recorded[0]["route"]});states.append(recorded[0])
    helper=shutil.which(str(native))
    if not helper:raise ValueError("Build gguf-gate-bounded-cycles first")
    helper=Path(helper).resolve(strict=True);stamps[helper]=source_stat(helper)
    monitor=Path("/usr/bin/time")
    if not monitor.is_file() or sys.platform not in ("darwin","linux"):raise ValueError("A Unix process RSS monitor is required for the bounded planner")
    work=Path(work).expanduser().resolve()
    if work.exists():raise FileExistsError(work)
    if shutil.disk_usage(work.parent).free<64*1024**2+16*1024**2:raise ValueError("Insufficient planner artifact reserve")
    source_sha=_sha256(source);target_sha=_sha256(target)
    initial_file,prior,initial_payloads,prior_inputs,initial_stamps=load_initial_cycle(initial_cycle_recording,
        source=source,target=target,source_sha=source_sha,target_sha=target_sha,block=block,expert_ids=expert_ids,width=width,hidden=hidden,mb=mb)
    stamps.update(initial_stamps)
    if any(data!=struct.pack(f"<{width}f",*state["norm"]) for data,state in zip(prior_inputs,states)):
        raise ValueError("Continuation requires the same four normalized inputs as the initial cycle plan")
    work.mkdir();inputs=[]
    for index,state in enumerate(states):
        file=work/f"input-{index}.f32";file.write_bytes(struct.pack(f"<{width}f",*state["norm"]))
        stamps[file]=source_stat(file)
        inputs.append({"file":str(file),"offset_bytes":0,"bytes":width*4})
    owned_initial={}
    for eid,payload in initial_payloads.items():
        file=work/f"expert-{eid}.initial.bin";file.write_bytes(payload.read_bytes());owned_initial[eid]=file;stamps[file]=source_stat(file)
    report={"schema":1,"artifact_kind":"bounded_gate_cycles","algorithm":"bounded_four_code_cycles_q3_v2","status":"running",
        "source":str(source),"source_sha256":source_sha,"target":str(target),"target_sha256":target_sha,
        "block":block,"expert_ids":list(expert_ids),"width":width,"hidden":hidden,"weight_type":"q3_K","encoding_mode":"q3_locked_scales",
        "initial_cycle_recording":str(initial_file),"initial_cycle_recording_sha256":_sha256(initial_file),
        "initial_payloads":{str(eid):{"file":str(file),"sha256":_sha256(file),"owned_copy":str(owned_initial[eid])} for eid,file in initial_payloads.items()},
        "max_cycles_per_row":max_cycles_per_row,"templates_per_group":templates_per_group,"weight_l2_penalty":weight_l2_penalty,
        "minimum_objective_decrease":1e-16,"initialization":"verified_cycle_recording;source remains original L2/protected reference","trace_inputs":state_records,"resource_budget":budget,
        "input_artifacts":{i["file"]:{"bytes":i["bytes"],"sha256":_sha256(i["file"])} for i in inputs},
        "helper_sha256":_sha256(helper),"helper_processes":0,"model_processes":0,"model_written":False,"experts":[],
        "scope":"Static protected CPU type-trait products;Metal edit is decoded-F32 reference,no Metal/full-model execution. Exact preservation covers these two prefills only,not complete answers or other contexts."}
    try:
        for eid in expert_ids:
            prefix=work/f"expert-{eid}";request={"algorithm":report["algorithm"],"width":width,"hidden":hidden,"max_cycles_per_row":max_cycles_per_row,
                "templates_per_group":templates_per_group,"weight_l2_penalty":weight_l2_penalty,"minimum_objective_decrease":1e-16,
                "source":{"file":str(source),"offset_bytes":tensor["file_offset"]+eid*mb,"bytes":mb},
                "target":{"file":str(target),"offset_bytes":other["file_offset"]+eid*mb,"bytes":mb},"initial":{"file":str(owned_initial[eid]),"offset_bytes":0,"bytes":mb},"inputs":inputs,"output_prefix":str(prefix)}
            spec=Path(str(prefix)+".request.json");spec.write_text(json.dumps(request,indent=2)+"\n")
            log=Path(str(prefix)+".log");started=time.perf_counter();report["helper_processes"]+=1;report["last_request"]=str(spec)
            with log.open("x") as stderr:
                process=subprocess.Popen([str(monitor),"-l" if sys.platform=="darwin" else "-v",str(helper)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,start_new_session=True)
                try:stdout,_=process.communicate(json.dumps(request),timeout=300)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.communicate();raise ValueError("Cycle helper exceeded300 seconds;process group stopped and attempt retained")
            storage=bound_log_storage(log)
            if process.returncode or len(stdout)>2*1024**2:raise ValueError("Native cycle planner failed: "+log.read_text()[-4096:])
            item=json.loads(stdout)
            pattern=r"^\s*(\d+)\s+maximum resident set size\s*$" if sys.platform=="darwin" else r"^\s*Maximum resident set size \(kbytes\):\s*(\d+)\s*$"
            usage=re.search(pattern,log.read_text(),re.MULTILINE)
            if not usage:raise ValueError("Native peak RSS evidence missing")
            peak=int(usage[1])*(1 if sys.platform=="darwin" else 1024)
            if peak>128*1024**2:raise ValueError("Bounded helper exceeded128 MiB peak RSS;attempt retained")
            item.update(peak_rss_bytes=peak,resource_monitor=str(monitor),resource_monitor_processes=1)
            if item["algorithm"]!=report["algorithm"] or item["width"]!=width or item["hidden"]!=hidden or item["model_written"] or item["model_processes"]:
                raise ValueError("Unexpected native cycle result")
            item["artifacts"]["initial"]=str(owned_initial[eid])
            item.update(expert_id=eid,status="planned",request_file=str(spec),elapsed_seconds=time.perf_counter()-started,
                log_storage=storage,artifact_fingerprints={f:{"bytes":Path(f).stat().st_size,"sha256":_sha256(f)} for f in item["artifacts"].values()})
            for sample in item["sample_cycles"]:
                sample["source_quant_block_file_offset"]=tensor["file_offset"]+eid*mb+sample["quant_block_offset_in_matrix"]
            report["experts"].append(item)
        if any(source_stat(p)!=stamp for p,stamp in stamps.items()):raise ValueError("Source/input/runtime changed while planning")
        changed=sum(e["changed_codes"] for e in report["experts"]);new_changed=sum(e["changed_from_initial_codes"] for e in report["experts"])
        report.update(status="completed",changed_codes=changed,numeric_gates_passed=all(e["numeric_gates_passed"] for e in report["experts"]) and new_changed>0,
            protected_products_bitwise_unchanged=all(e["protected_bit_differences"]==0 for e in report["experts"]),
            some_code_changed=changed>0,some_new_code_changed=new_changed>0,changed_from_initial_codes=new_changed,
            initial_integer_constraints_valid=all(e["initial_integer_constraints_valid"] for e in report["experts"]),
            initial_protected_products_bitwise_unchanged=all(e["initial_protected_bit_differences"]==0 for e in report["experts"]),
            no_template_truncation=all(e["template_truncation"]==0 for e in report["experts"]),scale_bytes_unchanged=all(e["scale_bytes_unchanged"] for e in report["experts"]))
        if sum(f.stat().st_size for f in work.iterdir() if f.is_file())+len(json.dumps(report))>16*1024**2:
            raise ValueError("Planner artifacts exceed16 MiB")
    except Exception as error:report.update(status="failed",error=str(error));raise
    finally:
        file=work/"cycles.json";report["recording_file"]=str(file)
        file.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report
