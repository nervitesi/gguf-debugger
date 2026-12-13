"""Audit a routed gate LoRA against captured inputs, gate deltas and logits."""
from __future__ import annotations

import math
from pathlib import Path
import struct

from .logits import _read_index,_read_row,compare_runs
from .gate_activation import gate_adapter_weights,validate_gate_key_binding
from .merge import _sha256
from .reader import GGUF
from .traces import _read_activation,iter_events


def _states(index,block,width,hidden,used):
    path,run=index[:2];result={}
    names={f"ffn_norm-{block}":("norm",[width,1,1,1],"f32"),
           f"ffn_moe_topk-{block}":("ids",[used,1,1,1],"i32"),
           f"ffn_moe_gate-{block}":("gate",[hidden,used,1,1],"f32")}
    for i,event in enumerate(iter_events(path,max_scan_bytes=1024**3)):
        if event.get("event") in ("debug_edit","debug_edit_skipped"):raise ValueError("Use unedited gate LoRA recordings")
        if event.get("event")!="tensor" or event.get("name") not in names:continue
        kind,shape,dtype=names[event["name"]]
        if (event.get("run_id")!=run["run_id"] or event.get("shape")!=shape or event.get("dtype")!=dtype or
                event.get("capture_partial") or event.get("captured_bytes")!=math.prod(shape)*4 or
                event.get("capture_layout")!="ggml_logical_axis_0_fastest"):
            raise ValueError("Capture complete single-row norm, I32 routing and F32 gate operands")
        key=(event["phase"],event["token_position_end_exclusive"]-1);state=result.setdefault(key,{})
        if kind in state:raise ValueError("Duplicate gate explanation snapshots")
        values=_read_activation(path,i,event,run["tensor_data_byte_order"],0,math.prod(shape))["values"]
        if not all(type(v) in (int,float) and math.isfinite(v) for v in values):raise ValueError("Nonfinite gate explanation operand")
        if kind=="ids" and (any(type(v) is not int for v in values) or len(set(values))!=used):
            raise ValueError("Expected distinct original routed expert IDs")
        state[kind]=values
    expected={(r["phase"],r["input_position"]) for r in index[2]}
    if set(result)!=expected or any(set(s)!={"norm","ids","gate"} for s in result.values()):
        raise ValueError("Capture every norm/route/gate row matching saved full logits")
    return result


def explain_gate_lora(reference,candidate,block,focus_tokens=()):
    """Only B(Ax) is decomposed. Downstream nonlinear logit changes are observed."""
    if type(block) is not int or block<0:raise ValueError("Block must be non-negative")
    comparison=compare_runs(reference,[candidate]);base,changed=_read_index(reference),_read_index(candidate)
    if (base[1]["source_files"]!=changed[1]["source_files"] or base[1].get("adapter_files") or
            len(changed[1].get("adapter_files",[]))!=1 or len(base[2])>64 or
            base[1]["architecture"]!="qwen2moe"):
        raise ValueError("Use one original-layout base, no reference adapter, one candidate gate adapter and <=64 fixed-input rows")
    vocab=base[1]["tokenizer"]["vocab_size"]
    if (not isinstance(focus_tokens,(list,tuple)) or len(focus_tokens)>16 or
            any(type(t) is not int or not 0<=t<vocab for t in focus_tokens) or len(set(focus_tokens))!=len(focus_tokens)):
        raise ValueError("Use <=16 distinct focus token IDs within the vocabulary")
    adapter_path=Path(changed[1]["adapter_files"][0]["path"])
    source_path=Path(base[1]["source_files"][0]["path"])
    weights=gate_adapter_weights(source_path,adapter_path)
    if block!=weights["block"]:raise ValueError("Single-row gate explanation requires the final block")
    width,hidden,count=(weights[k] for k in ("width","hidden","count"))
    with GGUF(source_path) as source:used=source._meta_scalar("qwen2moe.expert_used_count")
    matrices,selected,activation=(weights[k] for k in ("matrices","expert_ids","activation"))
    if weights["kind"]=="gate_key":
        validate_gate_key_binding(source_path,adapter_path)
        if not changed[1].get("gate_key_execution") or changed[1].get("gate_key_activation")!=activation:
            raise ValueError("Recorded gate-key operation differs from the saved model")
    elif changed[1].get("gate_key_execution"):
        raise ValueError("Recorded gate-key operation does not match a standard LoRA")
    left,right=(_states(index,block,width,hidden,used) for index in (base,changed))
    rows=[];maximum=0
    with base[3].open("rb") as f,changed[3].open("rb") as g:
        for i,(row,delta) in enumerate(zip(base[2],comparison["rows"])):
            key=(row["phase"],row["input_position"]);a,b=left[key],right[key]
            if (struct.pack(f"<{width}f",*a["norm"])!=struct.pack(f"<{width}f",*b["norm"]) or a["ids"]!=b["ids"]):
                raise ValueError("Identical normalized gate inputs and original route IDs are required")
            if any(not 0<=e<count for e in a["ids"]):raise ValueError("Route ID outside original adapter layout")
            experts=[];local=0;unselected=0
            for slot,expert in enumerate(a["ids"]):
                coefficient=math.fsum(v*x for v,x in zip(matrices["a"][expert*width:(expert+1)*width],a["norm"]))
                active=max(coefficient,0.0) if activation=="relu" else coefficient
                predicted=[active*v for v in matrices["b"][expert*hidden:(expert+1)*hidden]]
                observed=[y-x for x,y in zip(a["gate"][slot*hidden:(slot+1)*hidden],b["gate"][slot*hidden:(slot+1)*hidden])]
                error=max(abs(x-y) for x,y in zip(observed,predicted));local=max(local,error)
                if expert not in selected:unselected=max(unselected,max(abs(v) for v in observed))
                else:experts.append({"original_expert_id":expert,"routed":True,"slot":slot,
                    "key_coefficient_from_f32_operands":coefficient,"activated_key_coefficient":active,"max_abs_BAx_error":error,
                    "predicted_delta_l2":math.sqrt(math.fsum(v*v for v in predicted)),
                    "observed_delta_l2":math.sqrt(math.fsum(v*v for v in observed))})
            for expert in selected:
                if expert not in a["ids"]:experts.append({"original_expert_id":expert,"routed":False,
                                                        "key_coefficient_from_f32_operands":None})
            before=_read_row(f,vocab,base[1]["tensor_data_byte_order"]);after=_read_row(g,vocab,changed[1]["tensor_data_byte_order"])
            if not all(math.isfinite(v) for values in (before,after) for v in values):raise ValueError("Nonfinite explanation logits")
            focus=sorted(set(focus_tokens)|{delta["reference_argmax_token_id"],delta["candidates"][0]["argmax_token_id"]})
            rows.append({"prediction_step":i,"phase":row["phase"],"input_position":row["input_position"],
                         "original_route_ids":a["ids"],"experts":experts,"max_abs_BAx_error":local,
                         "unselected_max_abs_gate_delta":unselected,"logit_comparison":delta,
                         "focus_logits":[{"token_id":t,"reference":before[t],"candidate":after[t],"observed_delta":after[t]-before[t]} for t in focus]})
            maximum=max(maximum,local)
    return {"source_adapter":str(adapter_path),"source_adapter_sha256":_sha256(adapter_path),"block":block,
            "reference":str(base[0]),"candidate":str(changed[0]),"activation":activation,"formula":"B relu(Ax)" if activation=="relu" else "B(Ax)","rows":rows,"max_abs_BAx_error":maximum,
            "decomposition_validated":maximum<=1e-4,"validation_abs_tolerance":1e-4,
            "scope":"recorded routed gate delta B phi(Ax), with the saved activation phi, verified against fresh inference snapshots; downstream logit changes observed, not analytically decomposed; no full-answer correctness or mechanism claim"}
