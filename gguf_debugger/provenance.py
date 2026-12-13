"""Hash every model file identified by a completed native run."""
from __future__ import annotations

from pathlib import Path

from .reader import GGUF
from .traces import event_kind, iter_events


def source_stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"device": stat.st_dev, "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns}


def run_provenance(trace: str | Path) -> dict:
    events = iter_events(trace, max_scan_bytes=1024 * 1024 * 1024)
    run = next(events, None)
    if not run or event_kind(run) != "run" or not run.get("source_files"):
        raise ValueError("The trace must include a native source-file inventory")
    summary = None
    for event in events:
        if event_kind(event) == "summary":
            summary = event
    if summary is None or summary.get("status") != "completed":
        raise ValueError("The trace has no completed summary within the scan budget")

    sources = run["source_files"]
    files = []
    paths = set()
    total_tensors = 0
    expected_tensors = None
    for index, source in enumerate(sources):
        path = Path(source["path"]).resolve(strict=True)
        if path in paths:
            raise ValueError(f"Duplicate source path: {path}")
        paths.add(path)
        before = source_stat(path)
        if source.get("stat") is not None and before != source["stat"]:
            raise ValueError(f"Model source changed since inference: {path}")
        with GGUF(path) as model:
            if model.size_bytes != source["size_bytes"]:
                raise ValueError(f"Model source size changed since inference: {path}")
            split = model.inspect()["split"]
            if len(sources) > 1:
                if split["split.no"] != index or split["split.count"] != len(sources):
                    raise ValueError(f"Shard index or count mismatch: {path}")
                if index == 0:
                    expected_tensors = split["split.tensors.count"]
            elif (split["split.count"] or 1) != 1:
                raise ValueError("The trace inventory is missing model shards")
            digest = model.fingerprint()
            total_tensors += model.tensor_count
        if before != source_stat(path):
            raise ValueError(f"Model source changed while hashing: {path}")
        files.append({"path": str(path), "size_bytes": source["size_bytes"], "sha256": digest,
                      "shard_index": index, "matched_inference_stat": source.get("stat") is not None})
    if len(files) > 1 and expected_tensors != total_tensors:
        raise ValueError("Total tensor count does not match the first shard")
    adapters = []
    for source in run.get("adapter_files", []):
        path = Path(source["path"]).resolve(strict=True)
        before = source_stat(path)
        if before != source.get("stat") or path.stat().st_size != source.get("size_bytes"):
            raise ValueError(f"Adapter changed since inference: {path}")
        with GGUF(path) as adapter:
            digest = adapter.fingerprint()
        if before != source_stat(path):
            raise ValueError(f"Adapter changed while hashing: {path}")
        adapters.append({"path": str(path), "size_bytes": source["size_bytes"], "sha256": digest,
                         "matched_inference_stat": True})
    return {"run_id": run.get("run_id"), "trace": str(Path(trace).resolve()), "files": files,
            "adapters": adapters, "config": run, "tensor_count": total_tensors}
