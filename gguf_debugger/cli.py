"""Command-line interface; JSON on stdout, diagnostics on stderr."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .animation import animation_server, export_animation
from .capture_compare import compare_captures
from .coverage import plan_path_model
from .editing import completion_diagnosis, fit_readout_edit
from .laboratory import tokenize
from .expert_bundle import write_expert_bundle, write_expert_step
from .ffn_bundle import write_ffn_bundle
from .path_model import export_path_model, materialize_path_model
from .jobs import native_command
from .merge import merge_readout
from .expert_weights import scale_expert_weights
from .logits import compare_runs
from .provenance import run_provenance
from .reader import GGUF
from .readout import explain_readout
from .routing import moe_routing
from .rewrite import ablate_ffn, drop_blocks
from .traces import activation_read, trace_events, trace_summary


def safe_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return {"non_finite": repr(value)}
    if isinstance(value, dict):
        return {str(key): safe_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_json(item) for item in value]
    return value


def emit(value: Any, stream: Any = None) -> None:
    print(json.dumps(safe_json(value), ensure_ascii=False, indent=2, allow_nan=False),
          file=stream or sys.stdout)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="gguf-debug", description="Inspect GGUF files and record actual llama.cpp graph observations.")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    for command, help_text in [
        ("inspect", "Read the file header and tensor index without running the model"),
        ("metadata", "Read bounded metadata previews"),
        ("tensors", "List tensor shapes, types and file locations"),
        ("tensor", "Read a bounded tensor sample"),
        ("validate", "Validate structural offsets and known tensor sizes"),
        ("hash", "Read the entire file sequentially to compute SHA-256"),
    ]:
        item = commands.add_parser(command, help=help_text)
        item.add_argument("file")
        if command == "metadata":
            item.add_argument("--limit", type=int, default=40)
        elif command == "tensors":
            item.add_argument("--pattern", default="")
            item.add_argument("--offset", type=int, default=0)
            item.add_argument("--limit", type=int, default=50)
        elif command == "tensor":
            item.add_argument("name")
            item.add_argument("--start", type=int, default=0)
            item.add_argument("--count", type=int, default=16)
    summary = commands.add_parser("trace-summary", help="Summarize a native JSONL trace without loading it all into memory")
    summary.add_argument("file")
    animate = commands.add_parser("animate", help="Create an interactive HTML replay of recorded trace events")
    animate.add_argument("file", help="Native trace JSONL")
    animate.add_argument("output", help="New HTML file")
    animate.add_argument("--reference", help="Matching reference trace to compare saved logits")
    animate.add_argument("--max-events", type=int, default=1000)
    preview = commands.add_parser("animation-serve", help="Open an exported animation over a local HTTP address")
    preview.add_argument("file", help="Exported HTML")
    preview.add_argument("--port", type=int, default=0)
    provenance = commands.add_parser("provenance", help="Fingerprint all model shards named by a completed native run")
    provenance.add_argument("file", help="Native trace JSONL")
    compare = commands.add_parser("compare-logits", help="Compare full logits across fixed-token runs")
    compare.add_argument("file", help="Reference trace JSONL")
    compare.add_argument("candidates", nargs="+", help="One to three candidate trace files")
    compare.add_argument("--interaction", action="store_true", help="Candidates in order A, B and combined A+B")
    captures = commands.add_parser("compare-captures", help="Compare recorded tensors and full logits with matching fixed-token inputs")
    captures.add_argument("reference")
    captures.add_argument("candidate")
    diagnosis = commands.add_parser("diagnose-completion", help="Score the correct-prefix completion and locate the first divergent token")
    diagnosis.add_argument("file")
    explain = commands.add_parser("explain-readout", help="Verify and explain the final-projection LoRA delta against actual logits")
    explain.add_argument("reference")
    explain.add_argument("candidate")
    fit = commands.add_parser("fit-readout-edit", help="Fit an experimental persistent low-rank output-weight correction")
    fit.add_argument("--edit", action="append", required=True)
    fit.add_argument("--preserve", action="append", default=[])
    fit.add_argument("--output", required=True)
    fit.add_argument("--margin", type=float, default=2.0)
    fit.add_argument("--ridge", type=float, default=1e-6)
    fit.add_argument("--edit-policy", choices=("margin","divergent"), default="margin")
    tokens = commands.add_parser("tokenize", help="Read exact completion token IDs using vocabulary-only loading")
    tokens.add_argument("file")
    tokens.add_argument("--text", required=True)
    tokens.add_argument("--native", default=os.environ.get("GGUF_DEBUG_NATIVE", "gguf-trace"))
    merge = commands.add_parser("merge-readout", help="Merge a fitted sparse readout into a separate standalone GGUF")
    merge.add_argument("file")
    merge.add_argument("--adapter", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--precision", choices=("same","f16","f32"), default="same")
    merge.add_argument("--native", default="gguf-merge-readout")
    scale = commands.add_parser("scale-experts", help="Save static expert-weight scales in a copy-on-write full GGUF (Darwin)")
    scale.add_argument("file")
    scale.add_argument("output")
    scale.add_argument("--block", type=int, required=True)
    scale.add_argument("--expert", type=int, action="append", required=True)
    scale.add_argument("--factor", type=float, default=.5)
    scale.add_argument("--component", choices=("gate","up","down"), default="gate")
    scale.add_argument("--native", default="gguf-audit-expert-scale")
    for name, description in (
        ("ablate-ffn", "Zero specified Qwen2 FFN down projections in a new GGUF"),
        ("drop-blocks", "Remove whole dense Qwen2 blocks and byte-copy retained tensors into a new GGUF"),
    ):
        rewrite = commands.add_parser(name, help=description)
        rewrite.add_argument("file")
        rewrite.add_argument("output")
        rewrite.add_argument("--block", type=int, action="append", required=True)
    events = commands.add_parser("trace-events", help="Query selected events from a recorded trace")
    events.add_argument("file")
    events.add_argument("--pattern", default="")
    events.add_argument("--kind", default="")
    events.add_argument("--offset", type=int, default=0)
    events.add_argument("--limit", type=int, default=20)
    activation = commands.add_parser("activation", help="Read exact saved values from a trace's binary sidecar")
    activation.add_argument("file")
    activation.add_argument("trace_index", type=int)
    activation.add_argument("--start", type=int, default=0)
    activation.add_argument("--count", type=int, default=16)
    routing = commands.add_parser("moe-routing", help="Map captured MoE routing IDs to expert matrices in a GGUF")
    routing.add_argument("file", help="Native trace JSONL")
    routing.add_argument("--model", required=True, help="Original GGUF used by the trace")
    routing.add_argument("--offset", type=int, default=0)
    routing.add_argument("--limit", type=int, default=20)
    routing.add_argument("--max-ids", type=int, default=64)
    bundle = commands.add_parser("export-expert-op", help="Export an observed single-token MoE operation to GGUF")
    bundle.add_argument("file", help="Native trace JSONL")
    bundle.add_argument("index", type=int, help="Trace index of the observed MUL_MAT_ID operation")
    bundle.add_argument("--model", required=True)
    bundle.add_argument("--output", required=True)
    bundle.add_argument("--substitute", nargs=2, type=int, metavar=("SELECTED", "UNSELECTED"),
                        help="Replay a different expert against the same recorded input and reference")
    step = commands.add_parser("export-expert-step", help="Pack the observed MoE operations of one decode step in one GGUF")
    step.add_argument("file", help="Native trace JSONL")
    step.add_argument("epoch", type=int, help="Graph epoch of the observed decode step")
    step.add_argument("--model", required=True)
    step.add_argument("--output", required=True)
    ffn = commands.add_parser("export-ffn-block", help="Export a connected single-token Qwen2MoE FFN with its observed experts")
    ffn.add_argument("file", help="Native trace JSONL")
    ffn.add_argument("epoch", type=int)
    ffn.add_argument("block", type=int)
    ffn.add_argument("--model", required=True)
    ffn.add_argument("--output", required=True)
    ffn.add_argument("--output-token",type=int,action="append",help="Include a selected final-projection row; requires saved logits and final norm captures")
    path = commands.add_parser("export-path-model", help="Pack observed experts with the complete Qwen2MoE scaffold")
    path.add_argument("traces", nargs="+")
    path.add_argument("--model", required=True)
    path.add_argument("--output", required=True)
    path.add_argument("--runtime-only", action="store_true", help="Write a guarded sparse runtime directly, avoiding a duplicate compact file")
    path.add_argument("--initial", help="Retain this compact ID pool; all weights are copied from --model")
    plan = commands.add_parser("plan-path-model", help="Read-only route coverage and storage planning without copying weights")
    plan.add_argument("traces", nargs="+")
    plan.add_argument("--model", required=True)
    plan.add_argument("--initial")
    materialize = commands.add_parser("materialize-path-model", help="Adapt a compact path model to guarded native execution")
    materialize.add_argument("file")
    materialize.add_argument("output")
    trace = commands.add_parser("trace", help="Execute the native collector and persist real intermediate observations")
    trace.add_argument("file")
    trace.add_argument("--native", default=os.environ.get("GGUF_DEBUG_NATIVE", "gguf-trace"))
    trace.add_argument("--prompt", required=True)
    trace.add_argument("--output", required=True)
    trace.add_argument("--n-predict", type=int, default=8)
    trace.add_argument("--ctx-size", type=int, default=512)
    trace.add_argument("--gpu-layers", type=int, default=0)
    trace.add_argument("--threads", type=int, default=4)
    trace.add_argument("--filter", dest="filters", action="append", default=None)
    trace.add_argument("--max-events", type=int, default=256)
    trace.add_argument("--max-tensor-bytes", type=int, default=65536)
    trace.add_argument("--samples", type=int, default=8)
    trace.add_argument("--save-tensor-data", action="store_true")
    trace.add_argument("--lora", dest="adapters", action="append", default=[])
    trace.add_argument("--compact-path", action="store_true", help="Execute compact path weights directly with mandatory route checks")
    trace.add_argument("--audit-routing", action="store_true", help="Observe original Qwen2MoE routes as a numerical control")
    trace.add_argument("--max-total-bytes", type=int, default=16777216)
    trace.add_argument("--timeout", type=int, default=120)
    mcp = commands.add_parser("mcp", help="Start the optional MCP server over local stdio")
    mcp.add_argument("--root", required=True, help="Directory containing GGUF files accessible to tools")
    mcp.add_argument("--work", required=True, help="Directory for trace files")
    mcp.add_argument("--native", default=os.environ.get("GGUF_DEBUG_NATIVE"))
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "animation-serve":
            server = animation_server(args.file, args.port)
            print(f"http://127.0.0.1:{server.server_port}/replay", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
        if args.command == "mcp":
            from .mcp_server import serve
            serve(args.root, args.work, args.native)
            return 0
        if args.command == "trace-summary":
            result = trace_summary(args.file)
        elif args.command == "animate":
            result = export_animation(args.file, args.output, args.reference, args.max_events)
        elif args.command == "provenance":
            result = run_provenance(args.file)
        elif args.command == "compare-logits":
            result = compare_runs(args.file, args.candidates, interaction=args.interaction)
        elif args.command == "compare-captures":
            result = compare_captures(args.reference, args.candidate)
        elif args.command == "diagnose-completion":
            result = completion_diagnosis(args.file)
        elif args.command == "explain-readout":
            result = explain_readout(args.reference, args.candidate)
        elif args.command == "fit-readout-edit":
            result = fit_readout_edit(args.edit, args.preserve, args.output, args.margin, args.ridge, args.edit_policy)
        elif args.command == "tokenize":
            result = tokenize(args.native, args.file, args.text)
        elif args.command == "merge-readout":
            result = merge_readout(args.file,args.adapter,args.output,args.native,args.precision)
        elif args.command == "scale-experts":
            result = scale_expert_weights(args.file,args.output,args.block,args.expert,args.factor,args.component,args.native)
        elif args.command == "ablate-ffn":
            result = ablate_ffn(args.file, args.output, args.block)
        elif args.command == "drop-blocks":
            result = drop_blocks(args.file, args.output, args.block)
        elif args.command == "trace-events":
            result = trace_events(args.file, args.pattern, args.offset, args.limit, args.kind)
        elif args.command == "activation":
            result = activation_read(args.file, args.trace_index, args.start, args.count)
        elif args.command == "moe-routing":
            result = moe_routing(args.file, args.model, args.offset, args.limit, args.max_ids)
        elif args.command == "export-expert-op":
            result = write_expert_bundle(args.file, args.model, args.output, args.index, args.substitute)
        elif args.command == "export-expert-step":
            result = write_expert_step(args.file, args.model, args.output, args.epoch)
        elif args.command == "export-ffn-block":
            result = write_ffn_bundle(args.file, args.model, args.output, args.epoch, args.block,args.output_token)
        elif args.command == "export-path-model":
            result = export_path_model(args.traces, args.model, args.output, args.runtime_only, args.initial)
        elif args.command == "plan-path-model":
            result = plan_path_model(args.traces, args.model, args.initial)
        elif args.command == "materialize-path-model":
            result = materialize_path_model(args.file, args.output)
        elif args.command == "trace":
            source = Path(args.file).expanduser().resolve()
            with GGUF(source):
                pass
            output = Path(args.output).expanduser().resolve()
            if output.exists():
                raise ValueError("Output already exists; select a new trace filename.")
            if not 1 <= args.timeout <= 3600:
                raise ValueError("timeout must be 1..3600 seconds")
            output.parent.mkdir(parents=True, exist_ok=True)
            command = native_command(args.native, source, args.prompt, output,
                                     args.n_predict, args.ctx_size, args.gpu_layers, args.threads,
                                     args.filters, args.max_events, args.max_tensor_bytes, args.samples,
                                     args.save_tensor_data, args.max_total_bytes, adapters=args.adapters,
                                     compact_path=args.compact_path, audit_routing=args.audit_routing)
            completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stderr,
                                       stderr=sys.stderr, shell=False, timeout=args.timeout)
            if completed.returncode:
                raise ValueError(f"Native collector exited with code {completed.returncode}. A partial trace may remain at {output}.")
            result = trace_summary(output)
        else:
            with GGUF(Path(args.file).expanduser()) as model:
                if args.command == "inspect":
                    result = model.inspect()
                elif args.command == "metadata":
                    result = model.metadata(args.limit)
                elif args.command == "tensors":
                    result = model.tensors(args.pattern, args.offset, args.limit)
                elif args.command == "tensor":
                    result = model.read_tensor(args.name, args.start, args.count)
                elif args.command == "validate":
                    result = model.validate()
                    emit(result)
                    return 0 if result.get("ok") else 2
                elif args.command == "hash":
                    result = {"file": str(Path(args.file).resolve()), "sha256": model.fingerprint(),
                              "note": "Every file byte was read; this is identity verification, not model execution."}
                else:
                    raise ValueError("Unknown command")
        emit(result)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.TimeoutExpired) as error:
        emit({"error": str(error), "command": args.command}, stream=sys.stderr)
        return 2
    except KeyboardInterrupt:
        emit({"error": "Interrupted", "command": args.command}, stream=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
