"""Fit existing Q3_K codes against routed recorded products, without a model run."""
from __future__ import annotations
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time

from .gate_activation import gate_adapter_weights
from .gate_keys import _trajectory_budget,read_gate_states
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events


def optimize_gate_codes(source,adapter_file,initial_probe_file,edit_traces,preserve_traces,preserve_decode_traces,
        work,native,iterations=64,rho=.01,weight_l2_penalty=.001,
        protected_max_abs=.05,protected_l2_ratio=.25,edit_relative_max=.05):
    if (type(iterations) is not int or not 1<=iterations<=128 or any(type(v) not in (int,float) or not math.isfinite(v)
            for v in (rho,weight_l2_penalty,protected_max_abs,protected_l2_ratio,edit_relative_max))
            or not 1e-6<=rho<=100 or not 1e-8<=weight_l2_penalty<=1 or not 0<=protected_max_abs<=1
            or not 0<=protected_l2_ratio<=1 or not 1e-6<=edit_relative_max<=1):raise ValueError("Invalid bounded optimizer parameters")
    groups=[tuple(edit_traces),tuple(preserve_traces),tuple(preserve_decode_traces)]
    if not groups[0] or not (groups[1] or groups[2]) or sum(map(len,groups))>72:raise ValueError("Use edit/protected recordings and at most72 roles")
    budget,stamps=_trajectory_budget(groups,64*1024**2)
    source,adapter_file,initial_probe_file=(Path(p).expanduser().resolve(strict=True) for p in (source,adapter_file,initial_probe_file))
    if initial_probe_file.stat().st_size>2*1024**2:raise ValueError("Initial probe exceeds2 MiB")
    weights=gate_adapter_weights(source,adapter_file)
    if weights["kind"]!="lora" or weights["activation"]!="linear" or len(weights["expert_ids"])>4:
        raise ValueError("Use a linear original-ID rank-one LoRA for at most4 experts")
    block,width,hidden,count=(weights[k] for k in ("block","width","hidden","count"))
    source_hash=_sha256(source);adapter_hash=_sha256(adapter_file);probe=json.loads(initial_probe_file.read_text())
    if (source_hash!=weights["source_sha256"] or probe.get("status")!="completed" or probe.get("model_written") is not False
            or probe.get("source_sha256")!=source_hash or probe.get("adapter_sha256")!=adapter_hash
            or probe.get("encoding_mode")!="q3_locked_scales" or probe.get("gain")!=2
            or probe.get("expert_ids")!=weights["expert_ids"] or probe.get("block")!=block
            or probe.get("width")!=width or probe.get("hidden")!=hidden):raise ValueError("Initial frozen linear probe differs from the source/proposal")
    with GGUF(source) as model,GGUF(adapter_file) as adapter:
        tensor=model.tensor(f"blk.{block}.ffn_gate_exps.weight");used=model._meta_scalar("qwen2moe.expert_used_count")
        if (tensor["type_id"]!=11 or tensor["dimensions"]!=[width,hidden,count] or model.endian!="little"
                or adapter.endian!="little" or block!=model._meta_scalar("qwen2moe.block_count")-1
                or type(used) is not int or not 1<=used<=count or width>4096 or hidden>8192):
            raise ValueError("Use final-block original-layout canonical Q3_K weights")
        matrices={part:adapter.tensor(f"blk.{block}.ffn_gate_exps.weight.lora_{part}") for part in ("a","b")}
    helper=shutil.which(str(native))
    if not helper:raise ValueError("Build gguf-gate-code-opt first")
    for p in (source,adapter_file,initial_probe_file):stamps[p]=source_stat(p)
    initial={}
    for e in probe["experts"]:
        if e["expert_id"] in initial or e.get("status")!="probed":raise ValueError("Initial probe expert coordinates incomplete or duplicated")
        path=Path(e["artifacts"]["merged"]).resolve(strict=True);fp=e["artifact_fingerprints"][e["artifacts"]["merged"]]
        if path.stat().st_size!=tensor["nbytes"]//count or _sha256(path)!=fp["sha256"]:raise ValueError("Initial gate codes changed")
        initial[e["expert_id"]]=path;stamps[path]=source_stat(path)
    if set(initial)!=set(weights["expert_ids"]):raise ValueError("Initial probe does not cover every original expert")
    cache={};all_states=[];inputs=[];captured=0
    for role,traces in zip(("edit_prefill","preserve","preserve_decode"),groups):
        for trace in traces:
            path=Path(trace).expanduser().resolve(strict=True)
            if path not in cache:
                states,fp,more=read_gate_states(path,source,block,width,count,used);captured+=len(states)
                if captured>1024:raise ValueError("More than1024 unique captured states")
                if any(stamps[p]!=stamp for p,stamp in more.items()):raise ValueError("Recording changed after input preflight")
                locations={}
                for event in iter_events(path):
                    if event.get("event")!="tensor" or event.get("name")!=f"ffn_norm-{block}":continue
                    physical=event["buffer_backend"]
                    if physical not in ("CPU","MTL0"):raise ValueError("Unsupported physical gate input backend")
                    key=(event["graph_epoch"],event["phase"],event["token_position_end_exclusive"]-1)
                    locations[key]={"backend":"cpu" if physical=="CPU" else "metal",
                        "input":{"file":str(path)+".data.bin","offset_bytes":event["data_offset_bytes"],"bytes":width*4}}
                for state in states:state.update(locations[state["graph_epoch"],state["phase"],state["input_position"]])
                cache[path]=(states,fp)
            states,fp=cache[path];inputs.append({**fp,"role":role})
            for state in states:
                if role=="edit_prefill" and state["phase"]!="prefill":continue
                if role=="preserve_decode" and state["phase"]!="decode":continue
                all_states.append({**state,"role":role})
    selected={}
    for expert in weights["expert_ids"]:
        unique={};rows=[]
        for state in all_states:
            if expert not in state["route"]:continue
            key=(state["backend"],struct.pack(f"<{width}f",*state["norm"]))
            occurrence={k:state[k] for k in ("trace","graph_epoch","phase","input_position","role")}
            if key in unique:
                old=rows[unique[key]]
                if (old["role"]=="edit_prefill")!=(state["role"]=="edit_prefill"):
                    raise ValueError("Conflicting edit/protected roles at an identical input/backend")
                old["occurrences"].append(occurrence);continue
            unique[key]=len(rows)
            rows.append({"id":f"state{len(rows)}","backend":state["backend"],"role":state["role"],"input":state["input"],
                "phase":state["phase"],"input_position":state["input_position"],"trace":state["trace"],"original_route_ids":state["route"],
                "occurrences":[occurrence]})
        if not 1<=len(rows)<=256 or not any(s["role"]=="edit_prefill" for s in rows) or not any(s["role"]!="edit_prefill" for s in rows):
            raise ValueError("Each selected expert needs edit/protected constraints, at most256 distinct states")
        selected[expert]=rows
    output_bound=sum(tensor["nbytes"]//count+len(rows)*hidden*16+len(json.dumps(rows))
        +(iterations+1)*2048+len(rows)*2048 for rows in selected.values())
    if output_bound>16*1024**2:raise ValueError("Optimizer matrix/product/recording budget exceeds16 MiB")
    work=Path(work).expanduser().resolve();work.mkdir(parents=True,exist_ok=False)
    report={"schema":1,"artifact_kind":"discrete_gate_optimization","algorithm":"admm_product_preserving_q3_v1","status":"running",
        "source":str(source),"source_sha256":source_hash,"adapter":str(adapter_file),"adapter_sha256":adapter_hash,
        "initial_probe":str(initial_probe_file),"initial_probe_sha256":_sha256(initial_probe_file),"block":block,
        "expert_ids":weights["expert_ids"],"width":width,"hidden":hidden,"weight_type":"q3_K","encoding_mode":"q3_locked_scales",
        "gain":2,"iterations":iterations,"rho":rho,"weight_l2_penalty":weight_l2_penalty,"trace_inputs":inputs,
        "resource_budget":{**budget,"trace_roles":sum(map(len,groups)),"unique_captured_states":captured},
        "gates":{"protected_max_abs":protected_max_abs,"protected_l2_ratio_max":protected_l2_ratio,"edit_relative_max":edit_relative_max},
        "helper_sha256":_sha256(helper),"helper_processes":0,"model_processes":0,"model_written":False,"experts":[],
        "scope":"Nonconvex joint Q3_K code reconstruction at supplied development inputs only. No new inference, response-quality, causal-sufficiency, generalization or efficiency claim."}
    try:
        for expert,rows in selected.items():
            mb=tensor["nbytes"]//count
            request={"activation":"linear","weight_type":"q3_K","width":width,"hidden":hidden,"gain":2,"iterations":iterations,
                "rho":rho,"weight_l2_penalty":weight_l2_penalty,"gates":report["gates"],
                "weight":{"file":str(source),"offset_bytes":tensor["file_offset"]+expert*mb,"bytes":mb},
                "initial":{"file":str(initial[expert]),"offset_bytes":0,"bytes":mb},
                "key":{"file":str(adapter_file),"offset_bytes":matrices["a"]["file_offset"]+expert*width*4,"bytes":width*4},
                "delta":{"file":str(adapter_file),"offset_bytes":matrices["b"]["file_offset"]+expert*hidden*4,"bytes":hidden*4},
                "states":[{k:s[k] for k in ("id","backend","role","input")} for s in rows],"output_prefix":str(work/f"expert-{expert}")}
            request_file=work/f"expert-{expert}-request.json";request_file.write_text(json.dumps(request,indent=2)+"\n")
            before=time.monotonic();log_file=work/f"expert-{expert}.log";report["last_helper_log"]=str(log_file)
            with log_file.open("x") as diagnostics:
                process=subprocess.Popen([helper],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=diagnostics,text=True)
                report["helper_processes"]+=1
                try:stdout,_=process.communicate(json.dumps(request),timeout=300)
                except subprocess.TimeoutExpired:
                    process.kill();process.communicate();raise TimeoutError("Code optimizer exceeded its300 s bound; partial log retained")
            if process.returncode:raise ValueError("Code optimizer failed: "+log_file.read_text()[-2000:])
            result=json.loads(stdout)
            result.update(expert_id=expert,status="optimized",request_file=str(request_file),state_metadata=rows,
                elapsed_seconds=time.monotonic()-before,log_file=str(log_file),artifact_fingerprints={p:{"bytes":Path(p).stat().st_size,"sha256":_sha256(p)} for p in result["artifacts"].values()})
            if result["algorithm"]!=report["algorithm"] or not result["scale_bytes_unchanged"]:raise ValueError("Optimizer algorithm/scale guarantee mismatch")
            report["experts"].append(result)
        if any(source_stat(p)!=stamp for p,stamp in stamps.items()):raise ValueError("An optimizer input changed during fitting")
        derived=sum(f.stat().st_size for f in work.iterdir() if f.is_file())
        if derived+len(json.dumps(report,allow_nan=False))>16*1024**2:raise ValueError("Optimizer artifacts exceed16 MiB")
        report.update(status="completed",numerical_passed=all(e["numerical_passed"] for e in report["experts"]),derived_bytes=derived)
    except Exception as error:report.update(status="failed",error=str(error));raise
    finally:
        recording=work/"optimization.json";report["recording_file"]=str(recording)
        recording.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report
