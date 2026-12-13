"""Bounded native evaluation of a connected FFN bundle, with no model writes."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from .ffn_bundle import MAX_FFN_BYTES
from .provenance import source_stat


def replay_ffn_bundle(file, native, backend="CPU", gate_scale=1.0, *,
                      expert_ids=None, gate_deltas=None, margin_pairs=None,record_gate_products=False):
    if backend not in ("CPU", "MTL0"):
        raise ValueError("FFN replay backend must be CPU or MTL0")
    if (isinstance(gate_scale, bool) or not isinstance(gate_scale, (int, float))
            or not math.isfinite(gate_scale) or not 0 <= gate_scale <= 16):
        raise ValueError("Gate scale must be finite and in 0..16")
    request = {}
    if type(record_gate_products) is not bool:
        raise ValueError("record_gate_products must be boolean")
    if record_gate_products:
        request["record_gate_products"] = True
    if expert_ids is not None:
        if (not isinstance(expert_ids,(list,tuple)) or not 1 <= len(expert_ids) <= 64 or
                any(type(i) is not int or not 0 <= i < 1024 for i in expert_ids) or len(set(expert_ids)) != len(expert_ids)):
            raise ValueError("Select 1..64 distinct original expert IDs")
        request["expert_ids"] = list(expert_ids)
    if gate_deltas is not None:
        if not isinstance(gate_deltas,dict) or not 1 <= len(gate_deltas) <= 64:
            raise ValueError("Gate deltas must map original expert IDs to complete gate vectors")
        vectors = {}; count = 0
        for key,vector in gate_deltas.items():
            if (isinstance(key,bool) or not isinstance(key,(int,str)) or not str(key).isascii() or
                    not str(key).isdecimal() or not 0 <= int(key) < 1024 or str(int(key)) in vectors):
                raise ValueError("Invalid or duplicate gate delta expert ID")
            if (not isinstance(vector,(list,tuple)) or not vector or
                    any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>16 for v in vector)):
                raise ValueError("Gate delta vectors must be finite and within +/-16")
            count += len(vector)
            if count > 16384:
                raise ValueError("Gate deltas exceed 16384 components")
            vectors[str(int(key))] = list(vector)
        request["gate_deltas"] = vectors
    if margin_pairs is not None:
        if (not isinstance(margin_pairs,(list,tuple)) or not 1 <= len(margin_pairs) <= 2 or
                any(not isinstance(p,(list,tuple)) or len(p)!=2 or p[0]==p[1] or
                    any(type(i) is not int or not 0<=i<1048576 for i in p) for p in margin_pairs) or
                len({tuple(p) for p in margin_pairs}) != len(margin_pairs)):
            raise ValueError("Use one or two distinct target/competitor token pairs from the selected head")
        request["margin_pairs"] = [list(p) for p in margin_pairs]
    path = Path(file).expanduser().resolve(strict=True)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_FFN_BYTES:
        raise ValueError("FFN replay requires a nonempty bundle of at most 128 MiB")
    executable = shutil.which(str(native))
    if not executable:
        raise ValueError("Build gguf-ffn-replay beside the configured tracer")
    stamp = source_stat(path)
    started = time.perf_counter()
    with TemporaryDirectory(prefix="gguf-ffn-request-") as directory:
        command = [executable,str(path),backend,str(float(gate_scale))]
        if request:
            spec = Path(directory)/"request.json"
            spec.write_text(json.dumps(request,allow_nan=False))
            if spec.stat().st_size>1024*1024:
                raise ValueError("FFN request exceeds 1 MiB")
            command += ["--request",str(spec)]
        result = subprocess.run(command,capture_output=True,text=True,timeout=60,shell=False)
    if source_stat(path) != stamp:
        raise ValueError("FFN bundle changed during replay")
    if result.returncode:
        raise ValueError("Native FFN replay failed: " + result.stderr[-4096:])
    report = json.loads(result.stdout)
    report.update(bundle=str(path), elapsed_seconds=time.perf_counter() - started,
                  bundle_stat=stamp,
                  local_edit_request=request,
                  persistent_weight_edit=False)
    return report
