"""Fresh-context activation interventions followed by complete greedy answers.

Prediction step zero is prefill. Later steps consume the model's own previous
token. Full logits are compared only while the two input prefixes still agree.
"""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import threading
import uuid

from .laboratory import _atomic, _now, answer_metrics, grade
from .logits import MATCHED_CONFIG, _config_value, _read_index, _read_row
from .reader import GGUF
from .traces import iter_events
from .channels import channel_ranges as validate_channels

CAPTURE_BYTES = 16*1024*1024
COMPONENTS = {"moe_gate":"ffn_moe_gate", "moe_up":"ffn_moe_up", "moe_down":"ffn_moe_down", "ffn_out":"ffn_out"}


def common_prefix_effect(reference, candidate):
    left,right = _read_index(reference),_read_index(candidate)
    if (left[4] != right[4] or left[1]["source_files"] != right[1]["source_files"] or
            left[1]["adapter_files"] != right[1]["adapter_files"] or
            any(_config_value(left[1],k)!=_config_value(right[1],k) for k in MATCHED_CONFIG) or
            left[1]["prompt_token_ids"] != right[1]["prompt_token_ids"]):
        raise ValueError("Causal effects require the same model, adapters, tokenizer and prompt")
    rows=[]
    with left[3].open("rb") as a,right[3].open("rb") as b:
        for original,changed in zip(left[2],right[2]):
            if any(original[k] != changed[k] for k in ("input_token_id","input_position","phase","vocab_size")):break
            width=original["vocab_size"]
            av=_read_row(a,width,left[1]["tensor_data_byte_order"])
            bv=_read_row(b,width,right[1]["tensor_data_byte_order"])
            if not all(math.isfinite(v) for vs in (av,bv) for v in vs):raise ValueError("Nonfinite causal logits")
            rows.append({"prediction_step":len(rows),"phase":original["phase"],"input_position":original["input_position"],
                         "input_token_id":original["input_token_id"],"max_abs_logit_delta":max(abs(x-y) for x,y in zip(av,bv)),
                         "reference_argmax":max(range(width),key=av.__getitem__),
                         "candidate_argmax":max(range(width),key=bv.__getitem__)})
    return {"rows":rows,"all_inputs_match":len(rows)==len(left[2])==len(right[2]),
            "scope":"full logits on common input prefixes only; later free answers are graded separately"}


def start_causal_sequence(lab,lab_id,candidate,case_id,blocks,steps,factors,slots=(None,),
                          component="moe_gate",gpu_layers=0,ctx_size=128,n_predict=8,expert_groups=None,
                          channel_groups=None,all_prediction_steps=False,capture_bytes=CAPTURE_BYTES):
    def integers(values,low,high,limit):
        return (isinstance(values,(list,tuple)) and 1<=len(values)<=limit and
                all(type(v) is int and low<=v<high for v in values) and len(set(values))==len(values))
    if (type(all_prediction_steps) is not bool or type(capture_bytes) is not int or not 65536<=capture_bytes<=CAPTURE_BYTES or
            type(n_predict) is not int or not 1<=n_predict<=16 or type(ctx_size) is not int or not 16<=ctx_size<=4096 or
            n_predict>=ctx_size or type(gpu_layers) is not int or not 0<=gpu_layers<=999 or
            not integers(blocks,0,256,4) or
            (steps not in (None,[],()) if all_prediction_steps else not integers(steps,0,n_predict,16)) or
            type(component) is not str or component not in COMPONENTS or
            not isinstance(factors,(list,tuple)) or not 1<=len(factors)<=14 or
            any(type(f) not in (int,float) or not math.isfinite(f) or not -2<=f<=2 for f in factors) or
            not isinstance(slots,(list,tuple)) or not slots or len(slots)>14 or
            any(s is not None and (type(s) is not int or s<0) for s in slots)):
        raise ValueError("Use <=4 blocks, prediction steps within a <=16-token limit, finite factors -2..2 and valid slots")
    if expert_groups is not None and (component=="ffn_out" or list(slots)!=[None] or
            not isinstance(expert_groups,(list,tuple)) or not 1<=len(expert_groups)<=14 or
            any(not integers(group,0,1024,64) for group in expert_groups)):
        raise ValueError("Use <=14 groups of distinct original expert IDs, with no slot selector and a MoE component")
    groups=list(dict.fromkeys(tuple(sorted(group)) for group in expert_groups)) if expert_groups is not None else None
    if channel_groups is not None and (not isinstance(channel_groups,(list,tuple)) or not 1<=len(channel_groups)<=14):
        raise ValueError("Use <=14 groups of channel intervals")
    channels=list(dict.fromkeys(tuple(map(tuple,validate_channels(g))) for g in channel_groups)) if channel_groups is not None else [None]
    variations=list(dict.fromkeys((float(f),s,None) for f in factors for s in slots if f!=1)) if groups is None else [
        (float(f),None,g) for f in dict.fromkeys(factors) if f!=1 for g in groups]
    variations=[(f,s,g,c) for f,s,g in variations for c in channels]
    if len(variations)>14:raise ValueError("Use <=14 intervention combinations plus two fresh controls")
    trials=[{"kind":"observation_control","factor":None,"slot":None,"expert_ids":None,"channel_ranges":None},
            {"kind":"identity_control","factor":1.0,"slot":None,"expert_ids":None,"channel_ranges":None}]
    trials += [{"kind":"intervention","factor":f,"slot":s,"expert_ids":list(g) if g is not None else None,
                "channel_ranges":list(map(list,c)) if c is not None else None} for f,s,g,c in variations]
    with lab.lock:
        if lab.active_run is not None:raise ValueError("Another laboratory experiment is running")
        suite=lab._suite(lab_id,frozen=True);entry=lab._candidate(lab_id,candidate)
        case=next((c for c in suite["cases"] if c["id"]==case_id),None)
        if not case or case["split"]=="holdout":raise ValueError("Causal search cannot inspect holdout cases")
        with GGUF(entry["model"]) as model:
            arch=model._meta_scalar("general.architecture")
            prefix="qwen2moe" if arch=="qwen2moe_path" else arch
            layers=model._meta_scalar(str(prefix)+".block_count")
            if (prefix not in ("qwen2","qwen2moe") or not model.validate()["complete"] or
                    type(layers) is not int or not 1<=layers<=256 or max(blocks)>=layers or
                    (component=="ffn_out") != (prefix=="qwen2")):
                raise ValueError("Use ffn_out for dense Qwen2 or moe_gate/up/down for Qwen2MoE")
            used=model._meta_scalar(prefix+".expert_used_count") if prefix=="qwen2moe" else 0
            if type(used) is not int or not 0<=used<=64:raise ValueError("Unsupported routed expert configuration")
            if any(s is not None and s>=used for s in slots):raise ValueError("Expert slots require a routed MoE slot within expert_used_count")
            if groups is not None:
                count=model._meta_scalar(prefix+".expert_count")
                if type(count) is not int or not 1<=count<=1024 or any(v>=count for g in groups for v in g):
                    raise ValueError("Original expert ID is outside the model")
            if channel_groups is not None:
                part={"moe_gate":"gate_exps","moe_up":"up_exps","moe_down":"down_exps","ffn_out":"down"}[component]
                for block in blocks:
                    width=model.tensor(f"blk.{block}.ffn_{part}.weight")["dimensions"][1]
                    for ranges in channels:validate_channels(ranges,width)
            vocab=model.tensor("token_embd.weight")["dimensions"][1]
        logits_bytes=(n_predict+1)*vocab*4
        if logits_bytes>64*1024*1024:raise ValueError("Full logits would exceed the native 64 MiB limit")
        reserve=len(trials)*(capture_bytes+logits_bytes)+64*1024*1024
        if shutil.disk_usage(lab.jobs.work).free<reserve:raise ValueError(f"Insufficient disk for bounded causal trials: reserve {reserve} bytes")
        run_id=uuid.uuid4().hex
        nodes=[COMPONENTS[component]+"-"+str(block) for block in sorted(blocks)]
        state={"run_id":run_id,"mode":"causal_decode","state":"running","started":_now(),
               "dataset_sha256":suite["dataset_sha256"],"candidates":{candidate:entry},
               "config":{"gpu_layers":gpu_layers,"ctx_size":ctx_size,"n_predict":n_predict,"threads":4,
                         "blocks":sorted(blocks),"prediction_steps":list(range(n_predict+1)) if all_prediction_steps else sorted(steps),"component":component,"nodes":nodes,
                         "all_prediction_steps":all_prediction_steps,"capture_bytes_per_trial":capture_bytes,"stop_at_eog":True},
               "total":len(trials),"completed":0,"records":[],"controls_validated":False,
               "scope":"fresh observed contexts; step 0 scales every row present at the selected prefill node, which may contain only the final output row; later steps use greedy prefixes; routed slots may represent different experts per row; activation interventions are not persistent weight edits or necessity/sufficiency proofs"}
        state["config"]["expert_groups"]=[list(g) for g in groups] if groups is not None else None
        state["config"]["channel_groups"]=[list(map(list,g)) for g in channels] if channel_groups is not None else None
        path=lab._lab(lab_id)/"runs"/(run_id+".json");_atomic(path,state)
        cancel=threading.Event()
        thread=threading.Thread(target=_worker,args=(lab,lab_id,path,state,case,trials,cancel),daemon=True)
        lab.running[run_id]=(thread,cancel);lab.active_run=run_id
        lab._event(lab_id,"causal_decode_started",run_id=run_id,case_id=case_id,config=state["config"])
        thread.start()
        return {"lab_id":lab_id,"run_id":run_id,"state":"running","total":len(trials)}


def _worker(lab,lab_id,path,state,case,trials,cancel):
    try:
        name,entry=next(iter(state["candidates"].items()));config=state["config"]
        wanted={(step,node) for step in config["prediction_steps"] for node in config["nodes"]}
        baseline=None
        for trial in trials:
            if cancel.is_set():raise InterruptedError("Laboratory experiment cancelled")
            lab._candidate(lab_id,name)
            record={"case_id":case["id"],"split":case["split"],"candidate":name,**trial,"actions":[],"skipped_actions":[]}
            job=None
            try:
                job=lab.jobs.start(entry["model"],case["prompt"],timeout_seconds=300,interactive=True,stop_at_eog=True,
                    breakpoints=config["nodes"],save_logits=True,n_predict=config["n_predict"],ctx_size=config["ctx_size"],
                    gpu_layers=config["gpu_layers"],threads=4,adapters=entry["adapters"],
                    require_path_guard=entry["require_path_guard"],compact_path=entry.get("compact_path",False),
                    filters=[*config["nodes"],"ffn_moe_topk"],max_events=4096,max_tensor_bytes=config["capture_bytes_per_trial"],
                    max_total_bytes=config["capture_bytes_per_trial"],save_tensor_data=True)
                record.update(job_id=job["job_id"],trace=job["trace_path"])
                previous=-1;visited=set();reached_experts=set();ending=False
                while True:
                    paused=lab._pause(job["job_id"],previous,cancel)
                    if paused["state"]!="paused":break
                    ready=paused["debug"];previous=ready["pause_id"]
                    if ready["pause_kind"]=="token":
                        ending=bool(ready.get("top_tokens") and ready["top_tokens"][0]["is_eog"])
                        lab.jobs.step(job["job_id"],ready["step"])
                        continue
                    key=(ready["step"],ready["name"])
                    if key in wanted and not ending:
                        visited.add(key)
                        if trial["factor"] is not None:
                            lab.jobs.node_command(job["job_id"],previous,factor=trial["factor"],expert_slot=trial["slot"],expert_ids=trial["expert_ids"],
                                                  channel_ranges=trial["channel_ranges"])
                            edited=lab._pause(job["job_id"],previous,cancel)
                            check=edited.get("debug",{})
                            if (edited["state"]!="paused" or check.get("pause_kind")!="node" or check.get("edit_error") or
                                    any(check.get(k)!=ready[k] for k in ("step","name","graph_epoch","tensor_id"))):
                                raise ValueError("Intervention rejected: "+str(check.get("edit_error") or edited.get("log_tail",""))[-2000:])
                            selection=check.get("edit_result",{})
                            action={k:ready[k] for k in ("step","name","phase","position","graph_epoch","tensor_id","pause_id")}
                            if trial["channel_ranges"] is not None:
                                if selection.get("channel_ranges")!=trial["channel_ranges"] or selection.get("channel_axis")!=0:
                                    raise ValueError("Native channel selection audit is missing")
                                action["selection"]=selection
                            if trial["expert_ids"] is not None:
                                if selection.get("expert_ids")!=trial["expert_ids"] or selection.get("status") not in ("applied","not_selected"):
                                    raise ValueError("Native original-expert selection audit is missing")
                                selected=set(trial["expert_ids"])-set(selection["unselected_expert_ids"])
                                reached_experts.update((*key,expert) for expert in selected)
                                action["selection"]=selection
                            record["skipped_actions" if selection.get("status")=="not_selected" else "actions"].append(action)
                            previous=check["pause_id"]
                    lab.jobs.node_command(job["job_id"],previous)
                finished=lab._wait_job(job["job_id"],cancel)
                if finished["state"]!="completed":raise ValueError(finished.get("log_tail","")[-2000:])
                events=list(iter_events(record["trace"]))
                run=events[0];summary=events[-1]
                tokens=[e for e in events if e.get("event")=="token"]
                edits=[e for e in events if e.get("event")=="debug_edit"]
                skipped=[e for e in events if e.get("event")=="debug_edit_skipped"]
                if (run.get("replay_token_ids") or not run.get("stop_at_eog") or not run.get("interactive") or
                        any(e.get("selection")!="greedy" for e in tokens) or len(edits)!=len(record["actions"]) or
                        len(skipped)!=len(record["skipped_actions"]) or
                        summary.get("event")!="summary" or summary.get("status")!="completed"):
                    raise ValueError("Causal free generation or edit audit is incomplete")
                raw=bytes(b for e in tokens if not e.get("is_eog") for b in e["piece_bytes"])
                text=raw.decode("utf-8",errors="replace");complete=summary["stop_reason"]=="eog"
                expected=wanted
                if config["all_prediction_steps"]:
                    computed=len(_read_index(record["trace"])[2])
                    expected={(step,node) for step,node in wanted if step<computed}
                unreached=sorted(expected-visited)
                missing_experts=sorted({(*key,expert) for key in expected for expert in trial["expert_ids"] or []}-reached_experts)
                record.update(text=text,expected=case["expected"],stop_reason=summary["stop_reason"],answer_complete=complete,
                              verification=answer_metrics(case,text),answer_correct=grade(case,text) and complete,
                              token_ids=[e["token_id"] for e in tokens],unreached=[{"step":s,"node":n} for s,n in unreached],
                              unreached_experts=[{"step":s,"node":n,"expert_id":e} for s,n,e in missing_experts],skipped_edits=skipped,
                              visited_requested=[{"step":s,"node":n} for s,n in sorted(visited)],edits=edits,
                              schedule_completed=not unreached,
                              post_eog_unexecuted=[{"step":s,"node":n} for s,n in sorted(wanted-expected)] if complete else [],
                              result="not_reached" if unreached or (missing_experts and not record["actions"]) else
                                     "partially_reached" if missing_experts else "truncated" if not complete else "correct" if grade(case,text) else "incorrect")
                if baseline is None:
                    baseline=record
                else:
                    effect=common_prefix_effect(baseline["trace"],record["trace"])
                    record["common_prefix_effect"]=effect
                    if trial["kind"]=="identity_control":
                        state["controls_validated"]=(effect["all_inputs_match"] and all(r["max_abs_logit_delta"]==0 for r in effect["rows"]) and
                                                     not baseline["unreached"] and not unreached and baseline["answer_complete"] and complete)
                record["control_validated"]=state["controls_validated"] if trial["kind"]!="observation_control" else None
            except InterruptedError:raise
            except Exception as error:
                record.update(result="failed",error=str(error))
            finally:
                if job and lab.jobs.status(job["job_id"])["state"] in ("running","paused"):lab.jobs.cancel(job["job_id"])
            with lab.lock:
                state["records"].append(record);state["completed"]+=1;_atomic(path,state)
                lab._event(lab_id,"causal_decode_trial",run_id=state["run_id"],trial_kind=trial["kind"],result=record["result"],
                           factor=trial["factor"],slot=trial["slot"])
        state["state"]="completed"
    except InterruptedError as error:state.update(state="cancelled",error=str(error))
    except Exception as error:state.update(state="failed",error=str(error))
    finally:
        with lab.lock:
            try:
                state["ended"]=_now();_atomic(path,state)
                lab._event(lab_id,"run_finished",run_id=state["run_id"],state=state["state"])
            finally:lab.active_run=None
