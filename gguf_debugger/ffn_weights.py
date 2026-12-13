"""Measure a bounded gate-weight intervention through a conditional final FFN.

Only selected matrices are taken from the candidate model. The bundle's input,
router, other weights and comparison references are preserved. Temporary COW
bundles are implementation artifacts, never published as extracted models.
"""
from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
import time

from .expert_weights import _clonefile
from .ffn_bundle import MAX_FFN_BYTES
from .ffn_replay import replay_ffn_bundle
from .gate_weight_export import _audit_replacements, _row_selection
from .merge import _sha256
from .provenance import source_stat
from .reader import GGUF


def compare_ffn_gate_weights(bundle_file, candidate_file, native, *, backend="CPU",
                             expert_ids, margin_pairs, probe_top_row=True, row_ranges=None):
    """Return measured margins, surrogate row rankings and one real row reversion."""
    if backend not in ("CPU", "MTL0") or type(probe_top_row) is not bool:
        raise ValueError("Use CPU/MTL0 and a boolean probe_top_row")
    if (not isinstance(expert_ids, (list, tuple)) or not 1 <= len(expert_ids) <= 4
            or any(type(i) is not int or not 0 <= i < 1024 for i in expert_ids)
            or len(set(expert_ids)) != len(expert_ids)):
        raise ValueError("Select 1..4 distinct original expert IDs")
    if (not isinstance(margin_pairs, (list, tuple)) or not 1 <= len(margin_pairs) <= 2
            or any(not isinstance(p, (list, tuple)) or len(p) != 2 or p[0] == p[1]
                   or any(type(i) is not int or not 0 <= i < 1048576 for i in p) for p in margin_pairs)
            or len({tuple(p) for p in margin_pairs}) != len(margin_pairs)):
        raise ValueError("Use one or two distinct selected target/competitor token pairs")
    bundle = Path(bundle_file).expanduser().resolve(strict=True)
    candidate = Path(candidate_file).expanduser().resolve(strict=True)
    executable = shutil.which(str(native))
    if not executable:
        raise ValueError("Build gguf-ffn-replay first")
    executable = Path(executable).resolve(strict=True)
    if not bundle.is_file() or not 0 < bundle.stat().st_size <= MAX_FFN_BYTES:
        raise ValueError("Bundle must fit within128 MiB")
    if not candidate.is_file() or candidate.stat().st_size > 16 * 1024**3:
        raise ValueError("Candidate must be a complete original-layout model of at most16 GiB")
    stamps = {p: source_stat(p) for p in (bundle, candidate, executable)}
    started = time.perf_counter()
    regions, originals, payloads = [], {}, {}
    with GGUF(bundle) as packed, GGUF(candidate) as model:
        if (packed._meta_scalar("ffn_replay.schema") != "1" or packed.endian != "little"
                or model.version != 3 or model.endian != "little"
                or model._meta_scalar("general.architecture") != "qwen2moe"
                or model._meta_scalar("debugger.path.schema") is not None
                or any(k.startswith("split.") for k in model.metadata_value_ranges())
                or not model.validate()["complete"]):
            raise ValueError("Use a connected FFN bundle and complete original-layout Qwen2MoE v3")
        block = int(packed._meta_scalar("ffn_replay.block"))
        ids = json.loads(packed._meta_scalar("ffn_replay.original_expert_ids"))
        output_ids = json.loads(packed._meta_scalar("ffn_replay.output_token_ids"))
        count = model._meta_scalar("qwen2moe.expert_count")
        if (type(count) is not int or not 1 <= count <= 1024
                or any(i >= count for i in expert_ids)
                or not isinstance(ids, list) or not 1 <= len(ids) <= 64
                or any(type(i) is not int or not 0 <= i < count for i in ids) or len(set(ids)) != len(ids)
                or not isinstance(output_ids, list) or not 1 <= len(output_ids) <= 32
                or any(token not in output_ids for pair in margin_pairs for token in pair)
                or block != model._meta_scalar("qwen2moe.block_count") - 1):
            raise ValueError("Final block, original identities or selected projection rows differ")
        weight = packed.tensor("experts.gate")
        source = model.tensor(f"blk.{block}.ffn_gate_exps.weight")
        if (weight["type_id"] not in (0, 1, 11) or weight["type_id"] != source["type_id"]
                or weight["n_dimensions"] != 3 or source["n_dimensions"] != 3
                or source["dimensions"] != weight["dimensions"][:2] + [count]
                or weight["dimensions"][2] != len(ids)
                or not weight["nbytes"] or not source["nbytes"]
                or weight["nbytes"] % len(ids) or source["nbytes"] % count):
            raise ValueError("Candidate gate layout/type must match the bundle")
        width, hidden = weight["dimensions"][:2]
        matrix_bytes = weight["nbytes"] // len(ids)
        if (matrix_bytes != source["nbytes"] // count or width > 8192
                or hidden * len(ids) > 16384 or matrix_bytes % hidden
                or matrix_bytes * len(expert_ids) > 16 * 1024**2):
            raise ValueError("Gate intervention exceeds bounded component/byte limits")
        row_bytes = matrix_bytes // hidden
        selection = _row_selection(row_ranges, expert_ids, hidden)
        with bundle.open("rb") as before, candidate.open("rb") as after:
            for eid in expert_ids:
                if eid not in ids:
                    continue
                offset = weight["file_offset"] + ids.index(eid) * matrix_bytes
                candidate_offset = source["file_offset"] + eid * matrix_bytes
                before.seek(offset); original = before.read(matrix_bytes)
                after.seek(candidate_offset); payload = after.read(matrix_bytes)
                if len(payload) != matrix_bytes or len(original) != matrix_bytes:
                    raise ValueError("Truncated gate matrix")
                if weight["type_id"] == 11:
                    finite = all(math.isfinite(struct.unpack_from("<e", payload, i)[0]) for i in range(108, matrix_bytes, 110))
                else:
                    finite = all(math.isfinite(v[0]) for v in struct.iter_unpack("<f" if weight["type_id"] == 0 else "<e", payload))
                if not finite:
                    raise ValueError("Nonfinite candidate gate weights")
                candidate_sha = hashlib.sha256(payload).hexdigest()
                if selection is not None:
                    selected_payload = bytearray(original)
                    for first,stop in selection[str(eid)]:
                        selected_payload[first*row_bytes:stop*row_bytes] = payload[first*row_bytes:stop*row_bytes]
                    payload = bytes(selected_payload)
                originals[eid] = original
                payloads[eid] = payload
                regions.append({"expert_id": eid, "offset": offset, "bytes": matrix_bytes,
                    "candidate_offset": candidate_offset, "sha256": hashlib.sha256(payload).hexdigest(),
                    "original_sha256": hashlib.sha256(original).hexdigest()})
                if selection is not None:
                    regions[-1]["candidate_matrix_sha256"] = candidate_sha
    regions.sort(key=lambda r: r["offset"])
    reserve = 64 * 1024**2 + 3 * sum(r["bytes"] for r in regions)
    if shutil.disk_usage(bundle.parent).free < reserve:
        raise ValueError("Insufficient space for temporary COW changes and reserve")
    baseline = replay_ffn_bundle(bundle, executable, backend, margin_pairs=margin_pairs, record_gate_products=True)
    reports = []
    with TemporaryDirectory(prefix=".ffn-gate-effect-", dir=bundle.parent) as directory:
        temporary = Path(directory) / "conditional.gguf"
        _clonefile(bundle, temporary)
        if temporary.stat().st_ino == bundle.stat().st_ino:
            raise ValueError("Temporary intervention is a hard link")
        os.chmod(temporary, temporary.stat().st_mode | 0o200)
        with temporary.open("r+b") as handle:
            for r in regions:
                handle.seek(r["offset"]); handle.write(payloads[r["expert_id"]])
            handle.flush(); os.fsync(handle.fileno())
        byte_audit = _audit_replacements(bundle, temporary, regions)
        edited = replay_ffn_bundle(temporary, executable, backend, margin_pairs=margin_pairs, record_gate_products=True)
        if (baseline["selected_expert_ids"] != edited["selected_expert_ids"]
                or baseline["gate_products"]["normalized_input"] != edited["gate_products"]["normalized_input"]
                or not baseline["same_route"] or not edited["same_route"]):
            raise ValueError("Gate intervention changed upstream input or router")
        left = {e["expert_id"]: e["values"] for e in baseline["gate_products"]["experts"]}
        right = {e["expert_id"]: e["values"] for e in edited["gate_products"]["experts"]}
        for eid in left:
            if eid not in expert_ids and left[eid] != right[eid]:
                raise ValueError("An unselected gate output changed")
        primary = None
        for pair_index, (before, after) in enumerate(zip(baseline["margin_directions"], edited["margin_directions"])):
            if (before["target_token_id"], before["competitor_token_id"]) != (after["target_token_id"], after["competitor_token_id"]):
                raise ValueError("Margin identity changed")
            ga = {e["expert_id"]: e["values"] for e in before["experts"]}
            gb = {e["expert_id"]: e["values"] for e in after["experts"]}
            rows = []
            for region in regions:
                eid = region["expert_id"]
                for row in range(hidden):
                    delta = right[eid][row] - left[eid][row]
                    rows.append({"expert_id": eid, "row": row, "gate_delta": delta,
                        "source_gradient": ga[eid][row], "candidate_gradient": gb[eid][row],
                        "first_order": ga[eid][row] * delta,
                        "trapezoid": .5 * (ga[eid][row] + gb[eid][row]) * delta,
                        "candidate_row_offset_bytes": region["candidate_offset"] + row * row_bytes,
                        "bundle_row_offset_bytes": region["offset"] + row * row_bytes, "row_bytes": row_bytes})
            ranked = sorted(rows, key=lambda r: (-abs(r["trapezoid"]), r["expert_id"], r["row"]))
            actual = after["actual_margin"] - before["actual_margin"]
            reports.append({"target_token_id": before["target_token_id"], "competitor_token_id": before["competitor_token_id"],
                "source_margin": before["actual_margin"], "candidate_margin": after["actual_margin"], "actual_change": actual,
                "first_order_prediction": math.fsum(r["first_order"] for r in rows),
                "trapezoid_prediction": math.fsum(r["trapezoid"] for r in rows),
                "top_absolute_rows": ranked[:8],
                "top_helpful_rows": sorted((r for r in rows if r["trapezoid"] > 0), key=lambda r: -r["trapezoid"])[:8],
                "top_harmful_rows": sorted((r for r in rows if r["trapezoid"] < 0), key=lambda r: r["trapezoid"])[:8],
                "ranking_method": "Endpoint continuous decoded-weight gradients times actual native gate delta; surrogate, not individual-weight causality"})
            if pair_index == 0 and ranked and ranked[0]["trapezoid"] != 0:
                primary = ranked[0]
        row_probe = None
        if probe_top_row and primary is not None:
            row = primary["row"]; eid = primary["expert_id"]
            before_row = Path(directory) / "before-row.gguf"
            _clonefile(temporary, before_row)
            restored_bytes = originals[eid][row * row_bytes:(row + 1) * row_bytes]
            with temporary.open("r+b") as handle:
                handle.seek(primary["bundle_row_offset_bytes"])
                handle.write(restored_bytes)
                handle.flush(); os.fsync(handle.fileno())
            row_audit = _audit_replacements(before_row, temporary, [{"offset":primary["bundle_row_offset_bytes"],
                "bytes":row_bytes,"sha256":hashlib.sha256(restored_bytes).hexdigest()}])
            reverted = replay_ffn_bundle(temporary, executable, backend, margin_pairs=margin_pairs, record_gate_products=True)
            if (reverted["selected_expert_ids"] != edited["selected_expert_ids"]
                    or reverted["gate_products"]["normalized_input"] != edited["gate_products"]["normalized_input"]):
                raise ValueError("Row reversion changed upstream input/router")
            for e in reverted["gate_products"]["experts"]:
                for h,value in enumerate(e["values"]):
                    expected = left[eid][row] if (e["expert_id"],h) == (eid,row) else right[e["expert_id"]][h]
                    if value != expected:
                        raise ValueError("Row reversion changed another gate output or failed to restore the original")
            row_probe = {"selection": "Largest absolute trapezoid contribution of the first requested margin; ties original expert then row",
                "expert_id": eid, "row": row, "candidate_row_offset_bytes": primary["candidate_row_offset_bytes"],
                "row_bytes": row_bytes, "reversion": "Only this complete gate-weight row restored to bundle's original bytes",
                "predicted_first_margin_change_at_candidate": -primary["candidate_gradient"] * primary["gate_delta"],
                "measured_margin_changes": [b["actual_margin"] - a["actual_margin"] for a, b in zip(edited["margin_directions"], reverted["margin_directions"])],
                "byte_audit":row_audit,
                "replay": reverted}
    if any(source_stat(p) != stamp for p, stamp in stamps.items()):
        raise ValueError("An input or executable changed during weight diagnosis")
    return {"schema": 1, "bundle": str(bundle), "bundle_sha256": byte_audit["source_sha256"],
        "bundle_stat": stamps[bundle], "candidate_file": str(candidate), "candidate_stat": stamps[candidate],
        "candidate_binding_scope": "Only listed candidate gate matrices are read and hashed; unrelated candidate weights are not applied or certified",
        "native": str(executable), "native_sha256": _sha256(executable), "backend": backend, "block": block,
        "expert_ids": list(expert_ids), "unreached_expert_ids": sorted(set(expert_ids) - set(ids)),
        "row_ranges": selection,
        "selection_semantics": "Only listed output rows retain candidate codes; all other rows retain original bundle bytes" if selection is not None else "Complete selected candidate gate matrices",
        "changed_ranges": regions, "byte_audit": byte_audit, "baseline": baseline, "candidate_replay": edited,
        "margins": reports, "row_probe": row_probe, "native_processes": 2 + int(row_probe is not None),
        "temporary_bundle_retained": False, "persistent_weight_edit": False,
        "elapsed_seconds": time.perf_counter() - started,
        "scope": "Conditional final FFN weight intervention from fixed input; selected logits only. Row reversion is measured causality for this input, not proof of a single weight, full-answer quality, extraction or efficiency."}
