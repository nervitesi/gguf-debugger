"""Create a local animation from bounded, recorded trace events."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .logits import compare_runs
from .traces import iter_events

MAX_BYTES = 900_000
KINDS = {"tensor", "debug_ready", "debug_edit", "debug_edit_skipped", "debug_weight_view", "token", "logits", "summary", "error"}
FIELDS = {
    "event", "phase", "graph_epoch", "tensor_id", "event_index", "name", "op", "dtype", "shape",
    "buffer_backend", "captured_bytes", "capture_partial", "sample_stats", "samples", "omission_reason",
    "pause_kind", "pause_id", "step", "top_tokens", "edit_error", "factor", "expert_slot",
    "before_tensor_event_index", "after_tensor_event_index", "token_id", "piece", "logit", "selection",
    "input_position", "status", "tensor_events",
    "weight_view",
}


def animation_fragment(trace, reference=None, max_events=1000):
    if isinstance(max_events, bool) or not isinstance(max_events, int) or not 1 <= max_events <= 2000:
        raise ValueError("max_events must be 1..2000")
    events = iter_events(trace)
    run = next(events, {})
    if run.get("event") != "run":
        raise ValueError("Expected a trace starting with a run record")
    comparisons = {}
    if reference is not None:
        rows = compare_runs(reference, [trace])["rows"]
        comparisons = {row["input_position"]: row for row in rows}
    frames = []
    tensors = {}
    epoch = None
    active = None
    used = 0
    truncated = False
    for row in events:
        if row.get("event") not in KINDS:
            continue
        if row.get("graph_epoch") is not None and row["graph_epoch"] != epoch:
            tensors.clear()
            epoch = row["graph_epoch"]
        if row.get("event") == "tensor":
            compact = {key: row[key] for key in FIELDS if key in row}
            compact["sources"] = [{key: src.get(key) for key in ("tensor_id", "name", "dtype", "shape")}
                                  for src in row.get("sources", [])]
            tensors[row.get("tensor_id")] = compact
            active = compact
        else:
            compact = {key: row[key] for key in FIELDS if key in row}
            active = tensors.get(row.get("tensor_id")) if row.get("event") in ("debug_edit", "debug_edit_skipped", "debug_weight_view", "debug_ready") else None
        frame = {"event": compact, "tensor": active, "graph_epoch": epoch}
        position = row.get("input_position")
        if row.get("event") == "debug_ready" and row.get("pause_kind") == "token":
            position = row.get("next_position", 0) - 1
        if position in comparisons:
            frame["comparison"] = comparisons[position]
        size = len(json.dumps(frame, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
        if len(frames) >= max_events or used + size > MAX_BYTES:
            truncated = True
            break
        frames.append(frame)
        used += size
    if not frames:
        raise ValueError("The trace has no complete events to animate")
    data = {"model": Path(run.get("model", "GGUF")).name, "backend": run.get("backend_selection", ""),
            "filters": run.get("filters", []), "frames": frames, "truncated": truncated}
    encoded = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = Path(__file__).with_name("animation.html").read_text()
    return template.replace("__TRACE_DATA__", encoded), len(frames), truncated


def export_animation(trace, output, reference=None, max_events=1000):
    fragment, count, truncated = animation_fragment(trace, reference, max_events)
    page = ('<!doctype html><html lang="it"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Replay GGUF</title><body style="margin:24px;max-width:960px;color-scheme:light dark;background:Canvas;color:CanvasText">'
            + fragment + "</body></html>")
    path = Path(output).expanduser().absolute()
    with path.open("x", encoding="utf-8") as file:
        file.write(page)
    return {"output": str(path), "events": count, "truncated": truncated,
            "format": "HTML", "source": str(Path(trace).resolve())}


def animation_server(path, port=0):
    """Serve one exported recording on loopback, without directory access."""
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("port must be 0..65535")
    content = Path(path).read_bytes()
    if len(content) > 1024 * 1024:
        raise ValueError("Animation page exceeds 1 MiB")

    class RecordingHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/replay":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), RecordingHandler)
