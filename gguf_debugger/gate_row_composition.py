"""Compose existing whole Q3_K rows, without relabelling either optimizer plan."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from .expert_weights import _clonefile
from .gate_cycle_export import _code,_q8_k
from .gate_weight_export import _audit_replacements,_row_selection
from .laboratory import _atomic
from .merge import _sha256
from .multi_gate_export import validate_multi_gate_cycles
from .provenance import source_stat

KIND="gate_row_composition"
ALGORITHM="whole_row_multi_gate_q3_v1"
MAX_BYTES=16*1024**2
SCOPE=("Whole rows of existing codes from two independently validated plans;no optimization or added parameters. "
       "Integer protection is limited to their identical two CPU inputs. Native CPU/Metal effects,complete answers,"
       "generalization,sufficient extraction and lower real cost require separate measurements.")


def _parents(base_recording,donor_recording):
    files=[Path(f).expanduser().resolve(strict=True) for f in (base_recording,donor_recording)]
    if files[0]==files[1]:raise ValueError("Use two distinct multi-context plan recordings")
    parents=[validate_multi_gate_cycles(f) for f in files]
    base,source,regions,stamps,base_checks=parents[0]
    donor,other,donor_regions,other_stamps,donor_checks=parents[1]
    if (source!=other or base["source_sha256"]!=donor["source_sha256"]
            or any(base[k]!=donor[k] for k in ("block","width","hidden","expert_ids"))
            or [(r["expert_id"],r["offset"],r["bytes"]) for r in regions]!=[(r["expert_id"],r["offset"],r["bytes"]) for r in donor_regions]):
        raise ValueError("Parents must share original source,geometry and ordered original expert IDs")
    stamps=dict(stamps)
    for file,stamp in other_stamps.items():
        if file in stamps and stamps[file]!=stamp:raise ValueError("Shared parent input changed during validation")
        stamps[file]=stamp
    controls=[];protected=[]
    for i in range(2):
        left=files[0].parent/f"input-{i}.f32";right=files[1].parent/f"input-{i}.f32"
        raw=left.read_bytes()
        if raw!=right.read_bytes():raise ValueError("Both protected CPU inputs must be byte-identical across parents")
        _,codes=_q8_k(struct.unpack(f"<{base['width']}f",raw));controls.append(codes);protected.append(_sha256(left))
    return {"files":files,"plans":[base,donor],"source":source,"regions":[regions,donor_regions],"stamps":stamps,
            "controls":controls,"protected":protected,"checks":{"base":base_checks,"donor":donor_checks}}


def _unchanged(stamps):
    if any(source_stat(file)!=stamp for file,stamp in stamps.items()):raise ValueError("Composition input changed during validation")


def _matrix_checks(p,directory,parents):
    """Reconstruct provenance row by row, independently from the interval writer."""
    base=parents["plans"][0];width,hidden=base["width"],base["hidden"];rb=width//256*110
    selected=_row_selection(p["donor_row_ranges"],base["expert_ids"],hidden)
    if selected is None:raise ValueError("Explicit donor rows are required for every expert ID")
    expected=sorted(parents["regions"][0],key=lambda r:r["offset"])
    if len(p["regions"])!=len(expected):raise ValueError("Composition must contain every declared gate matrix")
    donors={r["expert_id"]:r for r in parents["regions"][1]};stamps=parents["stamps"]
    total=changed_codes=changed_bytes=from_base=groups=scales=selected_count=0;preview=[]
    with parents["source"].open("rb") as source:
        for region,origin in zip(p["regions"],expected):
            eid=origin["expert_id"];size=origin["bytes"];file=directory/f"expert-{eid}.mixed.bin"
            if (region.get("expert_id")!=eid or region.get("offset")!=origin["offset"] or region.get("bytes")!=size
                    or region.get("artifact")!=str(file) or file.is_symlink() or not file.is_file()
                    or file.stat().st_size!=size or _sha256(file)!=region.get("sha256")):
                raise ValueError("Use unchanged owned whole-matrix composition artifacts")
            total+=size
            if total>MAX_BYTES:raise ValueError("Composition matrices exceed16 MiB")
            stamps[file]=source_stat(file);payload=file.read_bytes();left=Path(origin["artifact"]).read_bytes();right=Path(donors[eid]["artifact"]).read_bytes()
            source.seek(origin["offset"]);original=source.read(size)
            if len(left)!=len(right) or len(left)!=len(original) or len(left)!=size or size!=hidden*rb:raise ValueError("Incomplete parent matrix")
            ranges=selected[str(eid)];selected_rows={r for start,stop in ranges for r in range(start,stop)};selected_count+=len(selected_rows)
            for row in range(hidden):
                a=original[row*rb:(row+1)*rb];b=payload[row*rb:(row+1)*rb]
                parent=right if row in selected_rows else left
                if b!=parent[row*rb:(row+1)*rb]:raise ValueError("Composition row differs from its declared base/donor provenance")
                old=left[row*rb:(row+1)*rb];byte_changes=sum(x!=y for x,y in zip(old,b));from_base+=byte_changes
                changed_bytes+=sum(x!=y for x,y in zip(a,b))
                if row in selected_rows and len(preview)<8:
                    preview.append({"expert_id":eid,"row":row,"bytes":rb,"changed_bytes_from_base":byte_changes})
                for offset in range(0,rb,110):
                    if a[offset+96:offset+110]!=b[offset+96:offset+110]:raise ValueError("Composition changed original scale bytes")
                    scales+=14
                for start in range(0,width,16):
                    delta=[_code(b,c)-_code(a,c) for c in range(start,start+16)];changed_codes+=sum(d!=0 for d in delta)
                    for q in parents["controls"]:
                        if sum(d*q[start+j] for j,d in enumerate(delta)):raise ValueError("Composition changed a protected integer group product")
                        groups+=1
    if not from_base or not changed_codes:raise ValueError("Donor selection must change base bytes and leave a nonzero source patch")
    _unchanged(stamps)
    return {"selected_donor_rows":selected_count,"donor_changed_bytes_from_base":from_base,"changed_codes_from_original":changed_codes,
            "changed_bytes_from_original":changed_bytes,"original_scale_bytes_checked":scales,"protected_integer_dot_checks":groups,
            "matrix_bytes":total,"preview_rows":preview,"preview_truncated":selected_count>len(preview)}


def plan_gate_row_composition(base_cycle_recording,donor_cycle_recording,donor_row_ranges,directory):
    directory=Path(directory).expanduser().absolute()
    if directory.exists() or directory.is_symlink():raise FileExistsError(directory)
    if not directory.parent.is_dir():raise ValueError("Use an existing parent work directory")
    directory=directory.parent.resolve(strict=True)/directory.name
    parents=_parents(base_cycle_recording,donor_cycle_recording);base=parents["plans"][0]
    rows=_row_selection(donor_row_ranges,base["expert_ids"],base["hidden"])
    if rows is None:raise ValueError("Declare donor rows explicitly;all other rows are kept from base")
    size=sum(r["bytes"] for r in parents["regions"][0])
    if size>MAX_BYTES or shutil.disk_usage(directory.parent).free<64*1024**2+2*size:raise ValueError("Insufficient composition artifact reserve")
    directory.mkdir();recording=directory/"composition.json"
    p={"schema":1,"artifact_kind":KIND,"algorithm":ALGORITHM,"status":"running","recording_file":str(recording),
       "base_cycle_recording":str(parents["files"][0]),"base_cycle_recording_sha256":_sha256(parents["files"][0]),
       "donor_cycle_recording":str(parents["files"][1]),"donor_cycle_recording_sha256":_sha256(parents["files"][1]),
       "source":str(parents["source"]),"source_sha256":base["source_sha256"],"block":base["block"],"expert_ids":base["expert_ids"],
       "width":base["width"],"hidden":base["hidden"],"donor_row_ranges":rows,"protected_input_sha256":parents["protected"],
       "parent_checks":parents["checks"],"model_processes":0,"helper_processes":0,"model_written":False,
       "native_validation_pending":True,"full_answer_validation_pending":True,"scope":SCOPE,"regions":[]}
    _atomic(recording,p)
    try:
        donors={r["expert_id"]:r for r in parents["regions"][1]};rb=base["width"]//256*110
        for region in parents["regions"][0]:
            eid=region["expert_id"];mixed=bytearray(Path(region["artifact"]).read_bytes());donor=Path(donors[eid]["artifact"]).read_bytes()
            for start,stop in rows[str(eid)]:mixed[start*rb:stop*rb]=donor[start*rb:stop*rb]
            file=directory/f"expert-{eid}.mixed.bin"
            with file.open("xb") as handle:handle.write(mixed)
            p["regions"].append({"expert_id":eid,"offset":region["offset"],"bytes":region["bytes"],"artifact":str(file),"sha256":_sha256(file)})
        p.update(_matrix_checks(p,directory,parents),status="completed",integer_constraints_passed=True,scale_bytes_unchanged=True)
        _atomic(recording,p);return p
    except Exception as error:p.update(status="failed",error=str(error));_atomic(recording,p);raise


def validate_gate_row_composition(recording):
    recording=Path(recording).expanduser().resolve(strict=True)
    if not recording.is_file() or recording.stat().st_size>2*1024**2:raise ValueError("Use a composition recording within2 MiB")
    p=json.loads(recording.read_text())
    if (p.get("schema")!=1 or p.get("artifact_kind")!=KIND or p.get("algorithm")!=ALGORITHM or p.get("status")!="completed"
            or p.get("model_written") is not False or p.get("model_processes")!=0 or p.get("helper_processes")!=0
            or any(p.get(k) is not True for k in ("integer_constraints_passed","scale_bytes_unchanged","native_validation_pending","full_answer_validation_pending"))):
        raise ValueError("Use a completed typed whole-row composition;not a relabelled optimizer artifact")
    stamp=source_stat(recording)
    for key in ("base_cycle_recording","donor_cycle_recording"):
        if _sha256(p[key])!=p[key+"_sha256"]:raise ValueError("Parent composition binding changed")
    parents=_parents(p["base_cycle_recording"],p["donor_cycle_recording"]);base=parents["plans"][0]
    if (p.get("source")!=str(parents["source"]) or p.get("source_sha256")!=base["source_sha256"]
            or any(p.get(k)!=base[k] for k in ("block","expert_ids","width","hidden"))
            or p.get("protected_input_sha256")!=parents["protected"] or p.get("parent_checks")!=parents["checks"]):
        raise ValueError("Composition parent identity/protection differs")
    checks=_matrix_checks(p,recording.parent,parents)
    if any(p.get(k)!=v for k,v in checks.items()):raise ValueError("Composition audit metrics differ")
    parents["stamps"][recording]=stamp;_unchanged(parents["stamps"])
    return p,parents["source"],sorted(p["regions"],key=lambda r:r["offset"]),parents["stamps"],checks


def export_gate_row_composition(recording,output):
    output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    if output.suffix.lower()!=".gguf" or not output.parent.is_dir():raise ValueError("Use a new GGUF output")
    p,source,regions,stamps,checks=validate_gate_row_composition(recording)
    if source.stat().st_dev!=output.parent.stat().st_dev:raise ValueError("Use the source filesystem for COW publication")
    free=shutil.disk_usage(output.parent).free
    if free<64*1024**2+3*checks["matrix_bytes"]:raise ValueError("Insufficient composition COW reserve")
    with TemporaryDirectory(prefix=".gate-row-composition-",dir=output.parent) as temporary:
        clone=Path(temporary)/"candidate.gguf";_clonefile(source,clone)
        if clone.stat().st_ino==source.stat().st_ino:raise ValueError("Composition clone is a source hard link")
        os.chmod(clone,clone.stat().st_mode|0o200)
        with clone.open("r+b") as handle:
            for region in regions:handle.seek(region["offset"]);handle.write(Path(region["artifact"]).read_bytes())
            handle.flush();os.fsync(handle.fileno())
        audit=_audit_replacements(source,clone,regions);_unchanged(stamps)
        if audit["source_sha256"]!=p["source_sha256"] or audit["changed_bytes_in_selected_ranges"]!=checks["changed_bytes_from_original"]:
            raise ValueError("Whole GGUF composition byte audit differs")
        os.link(clone,output)
    return {"output":str(output),"bytes":output.stat().st_size,"sha256":audit["candidate_sha256"],"source":str(source),"source_sha256":p["source_sha256"],
            "artifact_kind":KIND,"algorithm":ALGORITHM,"composition_recording":str(Path(recording).resolve()),"composition_recording_sha256":_sha256(recording),
            "block":p["block"],"expert_ids":p["expert_ids"],"donor_row_ranges":p["donor_row_ranges"],"changed_ranges":regions,"audit":audit,**checks,
            "integer_constraints_passed":True,"scale_bytes_unchanged":True,"parameter_count_unchanged":True,"adapter_required":False,
            "native_validation_pending":True,"full_answer_validation_pending":True,"storage_method":"Darwin independent COW inode;no full-copy fallback",
            "volume_free_bytes_before":free,"scope":SCOPE}
