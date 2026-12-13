"""Plan existing Q3_K codes against explicit source/target product references."""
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

KIND="multi_context_gate_cycles"
ALGORITHM="multi_context_four_code_cycles_q3_v3"


def plan_multi_gate_cycles(source,target,protected_traces,objective_traces,work,native,*,block,expert_ids,
                           max_cycles_per_row=256,templates_per_group=256,weight_l2_penalty=.0001):
    if (type(block) is not int or not 0<=block<256 or not isinstance(expert_ids,(list,tuple)) or not 1<=len(expert_ids)<=4
            or any(type(i) is not int or not 0<=i<1024 for i in expert_ids) or len(set(expert_ids))!=len(expert_ids)
            or type(max_cycles_per_row) is not int or not 1<=max_cycles_per_row<=256
            or type(templates_per_group) is not int or not 1<=templates_per_group<=256
            or type(weight_l2_penalty) not in (int,float) or not math.isfinite(weight_l2_penalty) or not 0<=weight_l2_penalty<=1):
        raise ValueError("Invalid multi-context geometry/parameters")
    if len(protected_traces)!=2 or not 1<=len(objective_traces)<=8:raise ValueError("Supply two CPU protected traces and one to eight objectives")
    for row in objective_traces:
        if (not isinstance(row,dict) or set(row)!={"trace_file","backend","reference","weight"}
                or row["backend"] not in ("cpu","metal") or row["reference"] not in ("source","target")
                or type(row["weight"]) not in (int,float) or not math.isfinite(row["weight"]) or not 0<row["weight"]<=16):
            raise ValueError("Each objective needs explicit trace_file,backend,source/target reference and positive weight<=16")
    if not any(r["reference"]=="target" for r in objective_traces):raise ValueError("At least one target objective is required")
    paths=[Path(f).expanduser().resolve(strict=True) for f in [*protected_traces,*[r["trace_file"] for r in objective_traces]]]
    if len(set(paths))!=len(paths):raise ValueError("Use distinct complete source recordings")
    budget,stamps=_trajectory_budget([paths],64*1024**2)
    source,target=(Path(f).expanduser().resolve(strict=True) for f in (source,target))
    for file in (source,target):stamps[file]=source_stat(file)
    with GGUF(source) as model,GGUF(target) as parent:
        if any(g.version!=3 or g.endian!="little" or g._meta_scalar("general.architecture")!="qwen2moe"
                or g._meta_scalar("debugger.path.schema") is not None or not g.validate()["complete"] or g.size_bytes>16*1024**3
                or any(k.startswith("split.") for k in g.metadata_value_ranges()) for g in (model,parent)):
            raise ValueError("Use complete original-layout Qwen2MoE v3 models")
        count=model._meta_scalar("qwen2moe.expert_count");used=model._meta_scalar("qwen2moe.expert_used_count")
        tensor=model.tensor(f"blk.{block}.ffn_gate_exps.weight");other=parent.tensor(tensor["name"])
        width,hidden=tensor["dimensions"][:2]
        if (block!=model._meta_scalar("qwen2moe.block_count")-1 or block!=parent._meta_scalar("qwen2moe.block_count")-1
                or type(count) is not int or not 1<=count<=1024 or type(used) is not int or not 1<=used<=count
                or any(eid>=count for eid in expert_ids) or tensor["type_id"]!=11 or other["type_id"]!=11
                or tensor["dimensions"]!=[width,hidden,count] or other["dimensions"]!=tensor["dimensions"]
                or parent._meta_scalar("qwen2moe.expert_count")!=count or width>4096 or width%256 or hidden>8192
                or not tensor["nbytes"] or tensor["nbytes"]%count):raise ValueError("Use same-layout final Q3_K gates and original expert IDs")
        mb=tensor["nbytes"]//count
        estimate=len(expert_ids)*(mb+hidden*(4+3*len(objective_traces))*4+(width//16)*templates_per_group*20)+1024**2
        if mb>8*1024**2 or estimate>16*1024**2:raise ValueError("Multi-context artifacts exceed16 MiB")
    bindings=[];states=[]
    for index,path in enumerate(paths):
        recorded,fp,more=read_gate_states(path,source,block,width,count,used);stamps.update(more)
        if fp["mode"]!="fixed_prefix" or not recorded or recorded[0]["phase"]!="prefill" or recorded[0]["graph_epoch"]!=1:
            raise ValueError("Use completed fixed-prefix source recordings;only epoch1 prefill is fitted")
        requested={"backend":"cpu","reference":"source","weight":0.} if index<2 else {k:objective_traces[index-2][k] for k in ("backend","reference","weight")}
        physical={e.get("buffer_backend") for e in iter_events(path) if e.get("name")==f"ffn_norm-{block}" and e.get("graph_epoch")==1}
        if physical!={"CPU" if requested["backend"]=="cpu" else "MTL0"}:raise ValueError("Declared objective backend differs from physical prefill capture")
        if any(eid not in recorded[0]["route"] for eid in expert_ids):raise ValueError("Every selected original expert must be routed in each prefill")
        bindings.append({**fp,**requested,"role":"protected_exact" if index<2 else "objective","graph_epoch":1,"phase":"prefill",
                         "original_route_ids":recorded[0]["route"],"ignored_decode_states":len(recorded)-1})
        states.append(recorded[0])
    helper=shutil.which(str(native))
    if not helper:raise ValueError("Build gguf-gate-multi-cycles first")
    helper=Path(helper).resolve(strict=True);stamps[helper]=source_stat(helper)
    monitor=Path("/usr/bin/time")
    if not monitor.is_file() or sys.platform not in ("darwin","linux"):raise ValueError("A Unix process RSS monitor is required")
    work=Path(work).expanduser().resolve()
    if work.exists():raise FileExistsError(work)
    if shutil.disk_usage(work.parent).free<80*1024**2:raise ValueError("Insufficient planner artifact reserve")
    source_sha,target_sha=_sha256(source),_sha256(target)
    work.mkdir();inputs=[]
    for index,state in enumerate(states):
        file=work/f"input-{index}.f32";file.write_bytes(struct.pack(f"<{width}f",*state["norm"]))
        stamps[file]=source_stat(file);inputs.append({"file":str(file),"offset_bytes":0,"bytes":width*4})
    report={"schema":1,"artifact_kind":KIND,"algorithm":ALGORITHM,"status":"running","source":str(source),"source_sha256":source_sha,
        "target":str(target),"target_sha256":target_sha,"block":block,"expert_ids":list(expert_ids),"width":width,"hidden":hidden,
        "weight_type":"q3_K","encoding_mode":"q3_locked_scales","initialization":"original_source_codes","objective_count":len(objective_traces),
        "max_cycles_per_row":max_cycles_per_row,"templates_per_group":templates_per_group,"weight_l2_penalty":weight_l2_penalty,"minimum_objective_decrease":1e-16,
        "trace_inputs":bindings,"resource_budget":budget,"input_artifacts":{i["file"]:{"bytes":i["bytes"],"sha256":_sha256(i["file"])} for i in inputs},
        "helper_sha256":_sha256(helper),"helper_processes":0,"model_processes":0,"model_written":False,"experts":[],
        "scope":"Two exact CPU products;multiple declared CPU/Q8_K and decoded-F32 Metal reference products at epoch1. No Metal/full-model execution or response-quality/efficiency guarantee."}
    try:
        for eid in expert_ids:
            prefix=work/f"expert-{eid}";request={"algorithm":ALGORITHM,"width":width,"hidden":hidden,"max_cycles_per_row":max_cycles_per_row,
                "templates_per_group":templates_per_group,"weight_l2_penalty":weight_l2_penalty,"minimum_objective_decrease":1e-16,
                "source":{"file":str(source),"offset_bytes":tensor["file_offset"]+eid*mb,"bytes":mb},
                "target":{"file":str(target),"offset_bytes":other["file_offset"]+eid*mb,"bytes":mb},"protected_inputs":inputs[:2],
                "objective_inputs":[{**operand,**{k:b[k] for k in ("backend","reference","weight")}} for operand,b in zip(inputs[2:],bindings[2:])],"output_prefix":str(prefix)}
            spec=Path(str(prefix)+".request.json");spec.write_text(json.dumps(request,indent=2)+"\n")
            log=Path(str(prefix)+".log");started=time.perf_counter();report["helper_processes"]+=1;report["last_request"]=str(spec)
            with log.open("x") as stderr:
                process=subprocess.Popen([str(monitor),"-l" if sys.platform=="darwin" else "-v",str(helper)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,start_new_session=True)
                try:stdout,_=process.communicate(json.dumps(request),timeout=300)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.communicate();raise ValueError("Multi-context helper exceeded300 seconds;process group stopped")
            storage=bound_log_storage(log)
            if process.returncode or len(stdout)>2*1024**2:raise ValueError("Native multi-context planner failed: "+log.read_text()[-4096:])
            item=json.loads(stdout)
            pattern=r"^\s*(\d+)\s+maximum resident set size\s*$" if sys.platform=="darwin" else r"^\s*Maximum resident set size \(kbytes\):\s*(\d+)\s*$"
            usage=re.search(pattern,log.read_text(),re.MULTILINE)
            if not usage:raise ValueError("Native peak RSS evidence missing")
            peak=int(usage[1])*(1 if sys.platform=="darwin" else 1024)
            if peak>128*1024**2:raise ValueError("Multi-context helper exceeded128 MiB RSS")
            if item["algorithm"]!=ALGORITHM or item["width"]!=width or item["hidden"]!=hidden or item["objective_count"]!=len(objective_traces) or item["model_written"] or item["model_processes"]:
                raise ValueError("Unexpected native multi-context result")
            item.update(expert_id=eid,status="planned",request_file=str(spec),request_fingerprint={"bytes":spec.stat().st_size,"sha256":_sha256(spec)},elapsed_seconds=time.perf_counter()-started,peak_rss_bytes=peak,resource_monitor=str(monitor),resource_monitor_processes=1,
                        log_storage=storage,artifact_fingerprints={f:{"bytes":Path(f).stat().st_size,"sha256":_sha256(f)} for f in item["artifacts"].values()})
            for sample in item["sample_cycles"]:sample["source_quant_block_file_offset"]=tensor["file_offset"]+eid*mb+sample["quant_block_offset_in_matrix"]
            report["experts"].append(item)
        if any(source_stat(f)!=stamp for f,stamp in stamps.items()):raise ValueError("Source/input/runtime changed while planning")
        changed=sum(e["changed_codes"] for e in report["experts"])
        report.update(status="completed",changed_codes=changed,some_code_changed=changed>0,numeric_gates_passed=all(e["numeric_gates_passed"] for e in report["experts"]) and changed>0,
            protected_products_bitwise_unchanged=all(e["protected_bit_differences"]==0 for e in report["experts"]),
            no_template_truncation=all(e["template_truncation"]==0 for e in report["experts"]),scale_bytes_unchanged=all(e["scale_bytes_unchanged"] for e in report["experts"]))
        if sum(f.stat().st_size for f in work.iterdir() if f.is_file())+len(json.dumps(report))>16*1024**2:raise ValueError("Planner artifacts exceed16 MiB")
    except Exception as error:report.update(status="failed",error=str(error));raise
    finally:
        file=work/"cycles.json";report["recording_file"]=str(file)
        file.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report
