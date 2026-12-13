"""Publish a standalone cloned GGUF from recorded same-type gate matrices.

This is an experimental weight candidate, independent of the preflight's
internal-delta fidelity. Complete response tests determine functional quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

from .expert_weights import _clonefile
from .gate_activation import gate_adapter_weights, validate_gate_key_binding
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF

MAX_ROW_INTERVALS = 160

def _audit_replacements(source, candidate, regions):
    """Check every byte, independently from the writer, in one streaming pass."""
    size=source.stat().st_size
    if candidate.stat().st_size!=size:raise ValueError("Candidate logical size changed")
    before=hashlib.sha256();after=hashlib.sha256();position=protected=changed=0
    with source.open("rb") as a,candidate.open("rb") as b:
        for region in [*regions,{"offset":size,"bytes":0}]:
            remaining=region["offset"]-position
            if remaining<0:raise ValueError("Overlapping or unsorted gate regions")
            while remaining:
                amount=min(1024**2,remaining);x=a.read(amount);y=b.read(amount)
                if len(x)!=amount or len(y)!=amount:raise ValueError("Truncated protected model payload")
                if x!=y:raise ValueError("Unexpected byte change outside selected gate matrices")
                before.update(x);after.update(y);remaining-=amount;position+=amount;protected+=amount
            digest=hashlib.sha256();remaining=region["bytes"]
            while remaining:
                amount=min(1024**2,remaining);x=a.read(amount);y=b.read(amount)
                if len(x)!=amount or len(y)!=amount:raise ValueError("Truncated gate matrix")
                before.update(x);after.update(y);digest.update(y)
                changed+=sum(p!=q for p,q in zip(x,y));remaining-=amount;position+=amount
            if region["bytes"] and digest.hexdigest()!=region["sha256"]:
                raise ValueError("Candidate gate matrix differs from its verified artifact")
    return {"source_sha256":before.hexdigest(),"candidate_sha256":after.hexdigest(),
            "protected_bytes_bitwise_identical":protected,"changed_bytes_in_selected_ranges":changed,
            "header_and_unselected_payloads_bitwise_identical":True}


def _row_selection(row_ranges, expert_ids, hidden):
    if row_ranges is None:return None
    if (not isinstance(row_ranges,dict) or set(row_ranges)!={str(e) for e in expert_ids}
            or type(hidden) is not int or not 1<=hidden<=8192):
        raise ValueError("row_ranges must name every selected original expert with canonical string IDs")
    selected={}
    for identity,ranges in row_ranges.items():
        if not isinstance(ranges,list) or len(ranges)>MAX_ROW_INTERVALS:
            raise ValueError(f"Use at most{MAX_ROW_INTERVALS} ordered disjoint row intervals per expert")
        copied=[];previous=0
        for pair in ranges:
            if (not isinstance(pair,(list,tuple)) or len(pair)!=2 or any(type(v) is not int for v in pair)
                    or not 0<=pair[0]<pair[1]<=hidden or pair[0]<previous):
                raise ValueError("Row intervals must be ordered disjoint integer [start,stop) ranges within the gate")
            copied.append(list(pair));previous=pair[1]
        selected[identity]=copied
    if not any(selected.values()):raise ValueError("At least one gate row must be selected")
    return selected


def export_gate_probe(probe_file, output, row_ranges=None):
    return _export_gate_payload(probe_file,output,row_ranges,"linear_gate_probe")


def export_gate_optimization(recording,output,allow_numeric_failure=False,diagnostic_reason=None):
    """Keep numeric failure explicit when publishing codes for a functional experiment."""
    if type(allow_numeric_failure) is not bool:raise ValueError("allow_numeric_failure must be boolean")
    return _export_gate_payload(recording,output,None,"discrete_gate_optimization",allow_numeric_failure,diagnostic_reason)


def _export_gate_payload(probe_file,output,row_ranges,expected_kind,allow_numeric_failure=False,diagnostic_reason=None):
    if sys.platform!="darwin":raise NotImplementedError("Gate candidate export requires Darwin clonefile; no full-copy fallback")
    probe_file=Path(probe_file).expanduser().resolve(strict=True)
    if not probe_file.is_file() or probe_file.stat().st_size>2*1024**2:
        raise ValueError("Probe JSON exceeds 2 MiB")
    probe=json.loads(probe_file.read_text())
    kind=probe.get("artifact_kind","linear_gate_probe")
    if kind!=expected_kind:raise ValueError("Use the exporter for this explicit artifact kind; do not relabel a discrete optimization as a linear probe")
    optimized=kind=="discrete_gate_optimization"
    if optimized:
        if (probe.get("algorithm")!="admm_product_preserving_q3_v1" or type(probe.get("numerical_passed")) is not bool
                or probe.get("model_processes")!=0 or probe.get("helper_processes")!=len(probe.get("expert_ids",[]))
                or any(type(e.get("numerical_passed")) is not bool for e in probe.get("experts",[]))
                or probe["numerical_passed"]!=all(e["numerical_passed"] for e in probe.get("experts",[]))):
            raise ValueError("Use a completed, explicitly labeled discrete-code optimization")
        if not probe["numerical_passed"] and (not allow_numeric_failure or not isinstance(diagnostic_reason,str)
                or not diagnostic_reason.strip() or len(diagnostic_reason)>1024):
            raise ValueError("Numeric gates failed; a declared diagnostic export and reason are required for a functional experiment")
    encoding=probe.get("encoding_mode","reencode")
    if encoding not in ("reencode","q3_locked_scales"):
        raise ValueError("Unknown gate proposal encoding mode")
    if (probe.get("schema")!=1 or probe.get("status")!="completed" or probe.get("model_written") is not False
            or type(probe.get("gain")) not in (int,float) or not math.isfinite(probe["gain"]) or abs(probe["gain"])>2):
        raise ValueError("Use a completed bounded linear gate preflight")
    selection=_row_selection(row_ranges,probe["expert_ids"],probe["hidden"])
    source,adapter=(Path(probe[key]).expanduser().resolve(strict=True) for key in ("source","adapter"))
    destination=Path(output).expanduser().absolute()
    if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
    if not destination.parent.is_dir() or destination.suffix.lower()!=".gguf":raise ValueError("Output must be a new GGUF in an existing directory")
    if source.stat().st_dev!=destination.parent.stat().st_dev:raise ValueError("COW export requires the same filesystem")
    stamps={p:source_stat(p) for p in (probe_file,source,adapter)}
    if optimized:
        initial=Path(probe["initial_probe"]).resolve(strict=True)
        if _sha256(initial)!=probe["initial_probe_sha256"]:raise ValueError("Optimization's initial frozen probe changed")
        stamps[initial]=source_stat(initial)
    weights=gate_adapter_weights(source,adapter)
    if weights["activation"]!="linear":raise ValueError("ReLU cannot be merged as a fixed linear matrix")
    if weights["kind"]=="gate_key":validate_gate_key_binding(source,adapter)
    if _sha256(adapter)!=probe["adapter_sha256"] or weights["source_sha256"]!=probe["source_sha256"]:
        raise ValueError("Probe proposal or source binding changed")
    with GGUF(source) as model:
        if (model.version!=3 or model.endian!="little" or model._meta_scalar("general.architecture")!="qwen2moe"
                or model._meta_scalar("debugger.path.schema") is not None or not model.validate()["complete"]
                or model.size_bytes>16*1024**3 or any(k.startswith("split.") for k in model.metadata_value_ranges())):
            raise ValueError("Use a complete original-layout single-file Qwen2MoE v3")
        tensor=model.tensor(f"blk.{weights['block']}.ffn_gate_exps.weight")
        count=model._meta_scalar("qwen2moe.expert_count")
        canonical={0:"f32",1:"f16",11:"q3_K"}
        if (probe["block"]!=weights["block"] or probe["expert_ids"]!=weights["expert_ids"]
                or not 1<=len(probe["expert_ids"])<=4 or tensor["type_id"] not in canonical
                or tensor["dimensions"]!=[probe["width"],probe["hidden"],count]
                or probe["weight_type"]!=canonical[tensor["type_id"]] or tensor["nbytes"]%count):
            raise ValueError("Probe gate coordinates/type differ from the source")
        matrix_bytes=tensor["nbytes"]//count;regions=[]
        if encoding=="q3_locked_scales" and tensor["type_id"]!=11:
            raise ValueError("Locked scales require original Q3_K weights")
        if matrix_bytes*len(probe["expert_ids"])>16*1024**2:raise ValueError("Gate replacements exceed 16 MiB")
        if len(probe["experts"])!=len(probe["expert_ids"]):raise ValueError("Incomplete selected expert matrices")
        for expert in probe["experts"]:
            identity=expert["expert_id"]
            if identity not in probe["expert_ids"] or expert.get("status")!=("optimized" if optimized else "probed"):
                raise ValueError("Every selected expert must have the matrix status for its artifact kind")
            path=Path(expert["artifacts"]["merged"]).resolve(strict=True)
            expected=expert["artifact_fingerprints"][expert["artifacts"]["merged"]]
            if path.stat().st_size!=matrix_bytes or expected["bytes"]!=matrix_bytes or _sha256(path)!=expected["sha256"]:
                raise ValueError("Merged gate artifact changed or has the wrong extent")
            data=path.read_bytes();weight_kind=tensor["type_id"]
            if weight_kind==11:
                finite=all(math.isfinite(struct.unpack_from("<e",data,i)[0]) for i in range(108,len(data),110))
            else:finite=all(math.isfinite(v[0]) for v in struct.iter_unpack("<f" if weight_kind==0 else "<e",data))
            if not finite:raise ValueError("Nonfinite merged gate values")
            if encoding=="q3_locked_scales":
                with source.open("rb") as handle:
                    handle.seek(tensor["file_offset"]+identity*matrix_bytes);original=handle.read(matrix_bytes)
                if len(original)!=matrix_bytes or any(original[i+96:i+110]!=data[i+96:i+110] for i in range(0,matrix_bytes,110)):
                    raise ValueError("Locked-scale artifact changed original Q3_K scale bytes")
            stamps[path]=source_stat(path)
            if selection is None:
                regions.append({"expert_id":identity,"offset":tensor["file_offset"]+identity*matrix_bytes,
                                "bytes":matrix_bytes,"artifact":str(path),"sha256":expected["sha256"]})
            else:
                row_bytes=matrix_bytes//probe["hidden"]
                for start,stop in selection[str(identity)]:
                    selected_bytes=data[start*row_bytes:stop*row_bytes]
                    regions.append({"expert_id":identity,"offset":tensor["file_offset"]+identity*matrix_bytes+start*row_bytes,
                        "bytes":len(selected_bytes),"artifact":str(path),"artifact_offset_bytes":start*row_bytes,
                        "row_start":start,"row_stop":stop,"row_bytes":row_bytes,"sha256":hashlib.sha256(selected_bytes).hexdigest()})
        regions.sort(key=lambda r:r["offset"])
        if len({e["expert_id"] for e in probe["experts"]})!=len(probe["expert_ids"]):raise ValueError("Duplicate gate expert coordinates")
        changed_bound=sum(r["bytes"] for r in regions)
        if changed_bound>16*1024**2:raise ValueError("Gate replacements exceed 16 MiB")
        free_before=shutil.disk_usage(destination.parent).free
        if free_before<64*1024**2+2*changed_bound:raise ValueError("Insufficient disk for changed extents and reserve")
        with tempfile.TemporaryDirectory(prefix=".gate-merge-",dir=destination.parent) as directory:
            temporary=Path(directory)/"candidate.gguf";_clonefile(source,temporary)
            if temporary.stat().st_ino==source.stat().st_ino:raise ValueError("Candidate is a hard link to source")
            os.chmod(temporary,temporary.stat().st_mode|0o200)
            with temporary.open("r+b") as handle:
                for region in regions:
                    with Path(region["artifact"]).open("rb") as artifact:
                        artifact.seek(region.get("artifact_offset_bytes",0));data=artifact.read(region["bytes"])
                    if len(data)!=region["bytes"]:raise ValueError("Incomplete selected gate row artifact")
                    handle.seek(region["offset"]);handle.write(data)
                handle.flush();os.fsync(handle.fileno())
            audit=_audit_replacements(source,temporary,regions)
            if audit["source_sha256"]!=probe["source_sha256"]:raise ValueError("Source no longer matches the frozen preflight")
            if not audit["changed_bytes_in_selected_ranges"]:raise ValueError("No selected gate code changed")
            with GGUF(temporary) as candidate:
                if not candidate.validate()["complete"] or candidate.size_bytes!=model.size_bytes:raise ValueError("Invalid cloned candidate")
            if any(source_stat(p)!=stamp for p,stamp in stamps.items()):raise ValueError("An input changed during gate export")
            os.link(temporary,destination)
    result={"output":str(destination),"bytes":destination.stat().st_size,"sha256":audit["candidate_sha256"],
        "source":str(source),"source_sha256":audit["source_sha256"],"probe":str(probe_file),"probe_sha256":_sha256(probe_file),
        "adapter_proposal":str(adapter),"adapter_proposal_sha256":probe["adapter_sha256"],"block":probe["block"],
        "gain":probe["gain"],"expert_ids":probe["expert_ids"],"tensor":tensor["name"],"type":tensor["type"],
        "encoding_mode":encoding,"scale_bytes_unchanged":True if encoding=="q3_locked_scales" else None,
        "row_ranges":selection,"selection_semantics":"Only listed output rows retain frozen merged codes; all other bytes remain original" if selection is not None else "Complete selected expert matrices",
        "changed_ranges":regions,"audit":audit,"parameter_count_unchanged":True,"adapter_required":False,
        "storage_method":"Darwin clonefile; independent inode; shared unchanged extents, no physical full-copy fallback",
        "volume_free_bytes_before":free_before,"volume_free_bytes_after":shutil.disk_usage(destination.parent).free,
        "scope":"Experimental standalone full-model GGUF with same-type gate replacements. Internal delta fidelity does not establish response quality. Full scaffold and logical size retained; no compression, acceleration or general-improvement claim."}
    if optimized:
        result.update(artifact_kind=kind,optimizer_algorithm=probe["algorithm"],numeric_gates_passed=probe["numerical_passed"],
            diagnostic_numeric_failure_export=not probe["numerical_passed"],diagnostic_reason=diagnostic_reason,
            optimization_recording=result.pop("probe"),optimization_recording_sha256=result.pop("probe_sha256"),
            initial_probe=probe["initial_probe"],initial_probe_sha256=probe["initial_probe_sha256"],
            scope="Experimental standalone GGUF from frozen optimized original-scale codes. Numeric status is retained explicitly; a diagnostic export is not a numeric pass, response-quality result, general improvement or efficiency claim.")
    return result
