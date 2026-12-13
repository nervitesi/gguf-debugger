"""Measure a linear expert gate proposal before any persistent model export."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess

from .gate_activation import gate_adapter_weights, validate_gate_key_binding
from .gate_explain import _states
from .logits import _read_index
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events


def probe_gate_merge(source, adapter_file, traces, work, native, gain=1.0, encoding_mode="reencode"):
    if (type(gain) not in (float, int) or not math.isfinite(gain) or abs(gain)>2
            or not isinstance(traces, (list, tuple)) or not 1<=len(traces)<=8):
        raise ValueError("Use <=8 completed original traces and a finite gain within +/-2")
    if encoding_mode not in ("reencode","q3_locked_scales"):
        raise ValueError("Use reencode or q3_locked_scales")
    source, adapter_file = (Path(p).expanduser().resolve(strict=True) for p in (source, adapter_file))
    helper = shutil.which(str(native))
    if not helper:
        raise ValueError("Build gguf-gate-merge-probe first")
    weights = gate_adapter_weights(source, adapter_file)
    if weights["activation"] != "linear":
        raise ValueError("A ReLU gate key is nonlinear and cannot be merged as one fixed B A matrix")
    if weights["kind"] == "gate_key":
        validate_gate_key_binding(source, adapter_file)
    if len(weights["expert_ids"])>4:
        raise ValueError("Probe at most four selected original experts")
    stamps = {p: source_stat(p) for p in (source, adapter_file)}
    source_hash = _sha256(source)
    if source_hash != weights["source_sha256"]:
        raise ValueError("Gate proposal belongs to a different source model")
    block,width,hidden,count = (weights[k] for k in ("block","width","hidden","count"))
    with GGUF(source) as base, GGUF(adapter_file) as adapter:
        matrix = base.tensor(f"blk.{block}.ffn_gate_exps.weight")
        used = base._meta_scalar("qwen2moe.expert_used_count")
        if (base.endian != "little" or adapter.endian != "little" or matrix["type_id"] not in (0,1,11)
                or not matrix["layout_valid"] or matrix["dimensions"] != [width,hidden,count]):
            raise ValueError("Use complete original-layout F32/F16/Q3_K gate weights")
        if encoding_mode=="q3_locked_scales" and matrix["type_id"]!=11:
            raise ValueError("q3_locked_scales requires canonical Q3_K gate weights")
        names = [f"blk.{block}.ffn_gate_exps." + (f"key_{p}" if weights["kind"]=="gate_key" else f"weight.lora_{p}") for p in ("a","b")]
        a,b = (adapter.tensor(name) for name in names)
    matrix_bytes = matrix["nbytes"]//count
    states=[];fingerprints=[]
    for number, trace in enumerate(traces):
        path=Path(trace).expanduser().resolve(strict=True);sidecar=Path(str(path)+".data.bin")
        for p in (path,sidecar):stamps[p]=source_stat(p)
        index=_read_index(path);run=index[1]
        if (run["architecture"]!="qwen2moe" or run["adapter_files"] or run["interactive"] or run["n_predict"]!=0
                or run["tensor_data_byte_order"]!="little" or len(run["source_files"])!=1
                or Path(run["source_files"][0]["path"]).resolve()!=source):
            raise ValueError("Use original unadapted completed fixed-prefix recordings from this source")
        captured=_states(index,block,width,hidden,used)
        locations={}
        for event in iter_events(path):
            if event.get("event")!="tensor" or event.get("name") not in (f"ffn_norm-{block}",f"ffn_moe_gate-{block}"):
                continue
            key=(event["phase"],event["token_position_end_exclusive"]-1)
            kind="input" if event["name"]==f"ffn_norm-{block}" else "gate"
            locations.setdefault(key,{})[kind]=event
        for step,(key,row) in enumerate(captured.items()):
            location=locations[key];physical=location["gate"]["buffer_backend"]
            if physical not in ("CPU","MTL0"):
                raise ValueError("Unsupported physical gate buffer backend")
            states.append({"id":f"trace{number}:step{step}","trace":str(path),"prediction_step":step,
                "phase":key[0],"input_position":key[1],"backend":"cpu" if physical=="CPU" else "metal",
                "routing_original_ids":row["ids"],
                "input":{"file":str(sidecar),"offset_bytes":location["input"]["data_offset_bytes"],"bytes":width*4},
                "gate_file":str(sidecar),"gate_offset":location["gate"]["data_offset_bytes"]})
        fingerprints.append({"trace":str(path),"trace_sha256":_sha256(path),"sidecar_sha256":_sha256(sidecar)})
    selected={e:[s for s in states if e in s["routing_original_ids"]] for e in weights["expert_ids"]}
    if any(len(rows)>32 for rows in selected.values()):
        raise ValueError("Probe at most 32 routed states per expert")
    estimate=sum(2*matrix_bytes+len(rows)*hidden*5*4 for rows in selected.values() if rows)
    if matrix_bytes>16*1024**2 or estimate>16*1024**2:
        raise ValueError("Gate probe exceeds the 16 MiB matrix or total artifact bound")
    work=Path(work).expanduser().absolute()
    if work.exists():raise FileExistsError(work)
    if shutil.disk_usage(work.parent).free<64*1024**2+estimate:
        raise ValueError("Insufficient disk for bounded gate probe artifacts and reserve")
    work.mkdir()
    result={"schema":1,"source":str(source),"source_sha256":source_hash,"adapter":str(adapter_file),
        "adapter_sha256":_sha256(adapter_file),"block":block,"expert_ids":weights["expert_ids"],
        "gain":gain,"weight_type":{0:"f32",1:"f16",11:"q3_K"}[matrix["type_id"]],"width":width,"hidden":hidden,
        "encoding_mode":encoding_mode,
        "trace_inputs":fingerprints,"helper_sha256":_sha256(helper),"model_processes":0,"model_written":False,
        "experts":[],"scope":"Representability of a linear proposal at supplied recorded inputs; no response correctness, final evaluation, causal sufficiency, parameter reduction or full-model export."}
    try:
        for expert, rows in selected.items():
            if not rows:
                result["experts"].append({"expert_id":expert,"status":"not_routed"});continue
            inputs=[]
            for row in rows:
                slot=row["routing_original_ids"].index(expert)
                inputs.append({"id":row["id"],"backend":row["backend"],"input":row["input"],
                    "reference":{"file":row["gate_file"],"offset_bytes":row["gate_offset"]+slot*hidden*4,"bytes":hidden*4}})
            request={"activation":"linear","weight_type":result["weight_type"],"width":width,"hidden":hidden,"gain":gain,"encoding_mode":encoding_mode,
                "weight":{"file":str(source),"offset_bytes":matrix["file_offset"]+expert*matrix_bytes,"bytes":matrix_bytes},
                "key":{"file":str(adapter_file),"offset_bytes":a["file_offset"]+expert*width*4,"bytes":width*4},
                "delta":{"file":str(adapter_file),"offset_bytes":b["file_offset"]+expert*hidden*4,"bytes":hidden*4},
                "states":inputs,"output_prefix":str(work/f"expert-{expert}")}
            (work/f"expert-{expert}-request.json").write_text(json.dumps(request,indent=2)+"\n")
            process=subprocess.run([helper],input=json.dumps(request),text=True,capture_output=True,timeout=60)
            if process.returncode:raise ValueError("Gate merge probe failed: "+process.stderr[-2000:])
            native_result=json.loads(process.stdout)
            if native_result.get("encoding_mode")!=encoding_mode:
                raise ValueError("Upgrade gguf-gate-merge-probe for the requested encoding mode")
            if encoding_mode=="q3_locked_scales" and (native_result.get("scale_bytes_unchanged") is not True
                    or native_result.get("protected_scale_bytes")!=width//256*hidden*14):
                raise ValueError("Native locked-scale guard did not verify every original scale")
            native_result.update(expert_id=expert,status="probed",request_file=str(work/f"expert-{expert}-request.json"),
                state_metadata=[{k:v for k,v in row.items() if k not in ("input","gate_file","gate_offset")} for row in rows])
            native_result["artifact_fingerprints"]={path:{"bytes":Path(path).stat().st_size,"sha256":_sha256(path)}
                                                   for path in native_result["artifacts"].values()}
            result["experts"].append(native_result)
        if any(source_stat(p)!=stamp for p,stamp in stamps.items()):
            raise ValueError("An input changed during the gate merge probe")
        result["status"]="completed"
    except Exception as error:
        result.update(status="failed",error=str(error));raise
    finally:
        recording=work/"probe.json";result["recording_file"]=str(recording)
        recording.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result
