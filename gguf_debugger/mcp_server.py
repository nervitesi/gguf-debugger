"""An optional MCP facade. Native tensors remain in local files, not in chat."""
from __future__ import annotations

from pathlib import Path
import copy
import json
import shutil
import uuid
import threading
import time
from typing import Any

from .jobs import TraceJobs
from .token_continuation import TokenContinuations
from .animation import animation_server, export_animation
from .ffn_bundle import write_ffn_bundle
from .ffn_replay import replay_ffn_bundle
from .ffn_weights import compare_ffn_gate_weights
from .path_model import export_path_model as write_path_model, materialize_path_model
from .capture_compare import compare_captures
from .coverage import plan_path_model
from .editing import completion_diagnosis
from .laboratory import Laboratory, multiplication_case, tokenize
from .logits import compare_runs, compare_observation
from .reader import GGUF
from .readout import explain_readout
from .merge import merge_readout
from .expert_weights import scale_expert_weights
from .expert_lora import export_gate_lora
from .gate_keys import fit_gate_keys
from .gate_explain import explain_gate_lora
from .gate_activation import export_gate_activation
from .weight_view import WeightDirectory
from .weight_recording import compare_recording
from .output_inverse import plan_output_weights, export_output_weights
from .output_response import plan_response_weights, export_response_weights
from .scalar_weight import plan_scalar_weight, export_scalar_weight
from .divergence import locate_divergence
from .affine_response import plan_affine_response, export_affine_response
from .last_ffn import plan_last_ffn, export_last_ffn
from .last_ffn_numerics import compare_last_ffn_numerics
from .python_cases import evaluate_python_cases
from .trace_python import evaluate_trace_cases
from .python_regression import compare_python_cases
from .metric_response import solve_metric_response
from .half_ffn import plan_half_ffn, export_half_ffn
from .float_ffn import plan_float_ffn, export_float_ffn
from .compiled_ffn_export import export_compiled_ffn
from .ffn_identifiability import explain_ffn_identifiability
from .ffn_response_compare import compare_ffn_responses
from .ffn_contrast import explain_ffn_change
from .ffn_matrix_attribution import compare_ffn_matrices
from .swiglu_attribution import explain_swiglu_change
from .gate_merge_probe import probe_gate_merge
from .gate_code_opt import optimize_gate_codes
from .gate_cycles import plan_gate_cycles
from .gate_cycle_export import export_gate_cycles
from .bounded_gate_cycles import plan_bounded_gate_cycles
from .bounded_gate_export import export_bounded_gate_cycles
from .multi_gate_cycles import plan_multi_gate_cycles
from .multi_gate_export import export_multi_gate_cycles
from .gate_row_composition import plan_gate_row_composition,export_gate_row_composition
from .gate_weight_export import export_gate_probe,export_gate_optimization
from .routing import moe_routing as query_routing
from .routing_atlas import (capture_budget as estimate_capture_budget, routing_compare as compare_routing,
                            routing_coverage as cover_routing, routing_summary as summarize_routing)
from .traces import (activation_read as read_activation,
                     trace_events as query_trace_events, trace_summary as summarize_trace)


def serve(root: str, work: str, native: str | None = None) -> None:
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:
        raise ImportError("Install the optional MCP interface with: python -m pip install -e '.[mcp]'") from error

    model_root = Path(root).expanduser().resolve(strict=True)
    if not model_root.is_dir():
        raise ValueError("--root must be a directory")
    jobs = TraceJobs(native, work)
    continuations = TokenContinuations(jobs)
    laboratory = Laboratory(jobs.work/"laboratory", jobs, [model_root, jobs.work])
    previews = []
    weight_directory=WeightDirectory()
    preview_lock = threading.Lock()
    server = FastMCP("gguf-debugger", instructions=(
        "Inspect GGUF files before execution. Static reads do not compute activations. "
        "trace_start executes the original model via the configured native llama.cpp collector; "
        "filters limit observation, not the dense model's computation or total RAM. "
        "Query bounded results. Activity is not proof of causal necessity. "
        "debug_start pauses at configured graph breakpoints and after prefill. "
        "debug_step advances one token in the same live context. debug_continue resumes a node pause. "
        "debug_modify scales editable dense/routed matrix outputs and records before/after tensors. "
        "debug_weight_view reads a bounded live weight tile plus input/output at the current node pause without reloading the model, and maps quantization blocks through cached GGUF directories. "
        "model_plan_gate_row_composition selects whole existing donor rows from two validated multi-context plans;native effects and complete answers must be tested after its typed export. "
        "lab_* tools create frozen oracle-labelled research datasets, run quality/cost comparisons, "
        "perform prefill causal sweeps and fit experimental persistent readout adapters. "
        "lab_causal_decode tests selected prediction steps and multiple blocks through complete greedy answers with two fresh controls. "
        "Use original expert_ids/expert_groups to follow fixed identities across routed rows and compact maps; skipped or partial selections are not complete interventions. "
        "Keep edit/preservation data separate from holdout; free generation is the correctness test. "
        "A readout correction is not proof of discovering the arithmetic mechanism or of compression. "
        "Use path_model_plan before large exports; route collection never consumes holdout. "
        "readout_explain verifies final-projection contributions. Keep numeric value and lexical format separate. "
        "model_refit_gate_keys keeps gate B fixed while protecting supplied development trajectories. "
        "expert_gate_explain audits actual routed B phi(Ax) changes, saved activation and signed keys; downstream logit deltas are observed, not analytically decomposed. "
        "model_export_gate_activation saves B relu(Ax) as an explicit project-runtime branch with unchanged A/B; ordinary LoRA engines reject the format. "
        "model_merge_readout persists a fitted sparse output correction in a separate GGUF; validate free generation after requantization. "
        "export_ffn_block and ffn_replay recompute a captured single-row module, optionally with selected final logits. Reference activations are comparison targets only. "
        "Inspect job_status and recorded tensors while paused. Capture budgets apply to the entire session. "
        "model_compare_ffn_matrices explains actual stored last-down neuron contributions from one passive query; before/after predictions are not new native or free-generation evidence. "
        "routing_summary, routing_compare and routing_coverage read recorded router tensors (margins, cross-trace "
        "changes, expert coverage) without execution; capture_budget sizes a capture from model dimensions before recording."))
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
    compute = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)

    def model_path(file: str) -> Path:
        candidate = Path(file).expanduser()
        if not candidate.is_absolute():
            candidate = model_root / candidate
        candidate = candidate.resolve(strict=True)
        if not candidate.is_relative_to(model_root) or not candidate.is_file():
            raise ValueError("File must be inside the configured model root")
        if candidate.suffix.lower() != ".gguf":
            raise ValueError("Only .gguf files are accepted")
        return candidate

    def artifact_model(file: str) -> Path:
        path = Path(file).expanduser()
        if not path.is_absolute(): path = jobs.work/path
        path = path.resolve(strict=True)
        if not any(path.is_relative_to(root) for root in (jobs.work, model_root)) or not path.is_file() or path.suffix.lower() != ".gguf":
            raise ValueError("Path model must be a .gguf inside configured model/work roots")
        return path

    @server.tool(annotations=compute)
    def model_merge_readout(file: str, adapter_file: str, precision: str = "same") -> dict[str, Any]:
        """Save a standalone GGUF with the fitted sparse output LoRA merged into output.weight. Inputs must be inside configured roots. same retains the head type and byte-copies unaffected rows; f16/f32 convert the head. Reload and test both backends before promotion. This is a persistent readout edit, not distillation."""
        base = artifact_model(file) if Path(file).is_absolute() else model_path(file)
        adapter = artifact_model(adapter_file)
        executable = shutil.which(jobs.native) if jobs.native else None
        if not executable: raise ValueError("Configure the native gguf-trace executable first")
        helper = Path(executable).with_name("gguf-merge-readout")
        return merge_readout(base,adapter,jobs.work/(uuid.uuid4().hex+"-merged.gguf"),str(helper),precision)

    @server.tool(annotations=compute)
    def model_scale_experts(file: str, block: int, expert_ids: list[int], factor: float = .5,
                            component: str = "gate") -> dict[str, Any]:
        """Persist static F32/F16/Q3_K expert weight scales in an independent full-model GGUF. Requires Darwin clonefile on the same filesystem; no full-copy fallback. Keeps the full scaffold and logical size, with shared unchanged disk extents. A native GGML audit checks decoded weight error before atomic publication. This applies on every use of the selected weights; replay/greedy/preservation tests are required before promotion."""
        source=artifact_model(file) if Path(file).is_absolute() else model_path(file)
        executable=shutil.which(jobs.native) if jobs.native else None
        if not executable:raise ValueError("Configure gguf-trace first")
        helper=Path(executable).with_name("gguf-audit-expert-scale")
        return scale_expert_weights(source,jobs.work/(uuid.uuid4().hex+"-expert-scaled.gguf"),block,expert_ids,factor,component,str(helper))

    @server.tool(annotations=compute)
    def model_probe_gate_merge(file: str, adapter_file: str, trace_files: list[str], gain: float = 1.0,
                               encoding_mode: str = "reencode") -> dict[str, Any]:
        """Test a linear gate B A proposal before export: <=4 original experts, <=8 completed fixed-prefix development traces, <=32 routed states/expert, <=16 MiB derived artifacts. Compare unchanged codes, codec roundtrip and merged original-type weights. encoding_mode=q3_locked_scales selects nearest Q3_K codes while preserving every original scale byte, with original-code ties; default reencode uses the existing codec. CPU uses its quantized-input reference; Metal recordings use a decoded-F32 reference, with residual against captured outputs. This does not execute Metal or the full model. Rejects nonlinear ReLU keys. Hashes/binds source, saves matrices/products and full JSON, never writes a model. Semantic split labels are not inferred. Returns bounded previews."""
        source=artifact_model(file) if Path(file).is_absolute() else model_path(file)
        if not 1<=len(trace_files)<=8:raise ValueError("Use one to eight trace files")
        paths=[]
        for file in trace_files:
            path=Path(file).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file() or path.suffix!=".jsonl":
                raise ValueError("Use trace .jsonl files inside configured roots")
            paths.append(path)
        executable=shutil.which(jobs.native) if jobs.native else None
        if not executable:raise ValueError("Configure gguf-trace first")
        result=probe_gate_merge(source,artifact_model(adapter_file),paths,
            jobs.work/(uuid.uuid4().hex+"-gate-merge-probe"),Path(executable).with_name("gguf-gate-merge-probe"),gain,encoding_mode)
        bounded=copy.deepcopy(result)
        for row in bounded["experts"]:
            if "states" in row:
                row["state_count"]=len(row["states"]);row["states_preview"]=row.pop("states")[:4]
                row.pop("state_metadata",None)
        return bounded

    @server.tool(annotations=compute)
    def model_optimize_gate_codes(file: str, adapter_file: str, initial_probe_recording: str,
            edit_trace_files: list[str], preserve_trace_files: list[str], preserve_decode_trace_files: list[str] | None = None,
            iterations: int = 64, rho: float = .01, weight_l2_penalty: float = .001,
            protected_max_abs: float = .05, protected_l2_ratio: float = .25, edit_relative_max: float = .05) -> dict[str, Any]:
        """Fit original-scale Q3_K codes jointly against recorded final-gate products: <=72 trajectory roles,64 MiB inputs,1024 captured states,256 routed constraints/expert,4 experts,128 bounded ADMM iterations. Initial matrices must be a frozen gain2 linear merge probe for this source/adapter. Edit-prefill target is2*B*(A*x_raw); protected/decode target is zero change. CPU uses Q8_K effective input; Metal a decoded-F32 reference. No model run, new model or parameter deletion. Nonconvex heuristic, no convergence or correctness guarantee. Returns bounded metrics and full recording; no export if numerical_passed=false."""
        groups=[edit_trace_files,preserve_trace_files,preserve_decode_trace_files or []]
        if sum(map(len,groups))>72:raise ValueError("Use at most72 trajectory roles")
        def recording_path(name):
            path=Path(name).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (model_root,jobs.work)):
                raise ValueError("Use recording files inside configured roots")
            return path
        paths=[[recording_path(name) for name in group] for group in groups]
        probe=recording_path(initial_probe_recording)
        body=json.loads(probe.read_text()) if probe.stat().st_size<=2*1024**2 else None
        if body is None:raise ValueError("Initial probe exceeds2 MiB")
        for expert in body.get("experts",[]):recording_path(expert["artifacts"]["merged"])
        executable=shutil.which(jobs.native) if jobs.native else None
        if not executable:raise ValueError("Configure gguf-trace first")
        result=optimize_gate_codes(artifact_model(file),artifact_model(adapter_file),probe,*paths,
            jobs.work/(uuid.uuid4().hex+"-gate-code-opt"),Path(executable).with_name("gguf-gate-code-opt"),
            iterations,rho,weight_l2_penalty,protected_max_abs,protected_l2_ratio,edit_relative_max)
        bounded=copy.deepcopy(result);bounded["trace_input_count"]=len(bounded.pop("trace_inputs"))
        for expert in bounded["experts"]:
            expert["state_count"]=len(expert["states"]);expert["states_preview"]=expert.pop("states")[:4]
            expert.pop("state_metadata",None);history=expert.pop("history");expert["history_count"]=len(history);expert["history_preview"]=history[:2]+history[-2:]
        return bounded

    @server.tool(annotations=compute)
    def model_export_gate_probe(probe_recording: str, row_ranges: dict[str,list[list[int]]] | None = None) -> dict[str, Any]:
        """Publish an EXPERIMENTAL standalone full-model GGUF from frozen same-type gate codes. Optional row_ranges maps EVERY original expert ID (canonical string) to <=160 ordered disjoint [start,stop) output-row ranges. Only listed rows retain probe codes; empty lists restore that whole expert to original. Other rows/experts and all header/parameter geometry remain original; no requantization. Omit for complete probed matrices. Requires Darwin clonefile and configured roots, <=16 MiB selected payload, full protected-byte/SHA audit before atomic publication; no source overwrite, full-copy fallback or inference adapter. Complete free-response tests determine quality. Shared extents do not imply fewer parameters, RAM or faster inference."""
        path=Path(probe_recording).expanduser()
        if not path.is_absolute():path=jobs.work/path
        path=path.resolve(strict=True)
        if (not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file()
                or path.suffix!=".json" or path.stat().st_size>2*1024**2):
            raise ValueError("Use a bounded probe JSON inside configured roots")
        body=json.loads(path.read_text())
        artifact_model(body["source"]);artifact_model(body["adapter"])
        for expert in body["experts"]:
            blob=Path(expert["artifacts"]["merged"]).resolve(strict=True)
            if not any(blob.is_relative_to(root) for root in (model_root,jobs.work)) or not blob.is_file():
                raise ValueError("Merged matrices must be inside configured roots")
        result=export_gate_probe(path,jobs.work/(uuid.uuid4().hex+"-gate-weights.gguf"),row_ranges=row_ranges)
        recording=jobs.work/(uuid.uuid4().hex+"-gate-export.json");result["recording_file"]=str(recording)
        recording.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        return result

    @server.tool(annotations=compute)
    def model_plan_gate_cycles(file: str, target_file: str, protected_trace_files: list[str], edit_trace_files: list[str],
            block: int, expert_ids: list[int], max_cycles_per_row: int = 64, templates_per_group: int = 16,
            weight_l2_penalty: float = .0001) -> dict[str, Any]:
        """Plan original-scale Q3_K code changes: two protected CPU prefills,one CPU and one Metal edit prefill,<=4 routed original experts. Pair-balanced four-code cycles in16-value scale groups conserve both protected Q8_K integer products; verify actual CPU type-trait products bitwise. Target products come from selected matrices of target_file. Greedy bounded fit,<=256cycles/row,16templates/group,16MiB artifacts;no global optimum/full-answer guarantee. Metal is decoded-F32 reference,not executed. Source immutable,no model export. Full products/code samples in recording_file; export only through the typed cycle exporter."""
        source=artifact_model(file);target=artifact_model(target_file)
        if len(protected_trace_files)!=2 or len(edit_trace_files)!=2:raise ValueError("Supply exactly two protected CPU and CPU/Metal edit traces")
        def trace_path(name):
            path=Path(name).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file() or path.suffix!=".jsonl":
                raise ValueError("Use source traces inside configured roots")
            return path
        executable=shutil.which(jobs.native) if jobs.native else None
        if not executable:raise ValueError("Configure gguf-trace first")
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):raise ValueError("Wait for running traces before planning cycles")
            result=plan_gate_cycles(source,target,[trace_path(p) for p in protected_trace_files],[trace_path(p) for p in edit_trace_files],
                jobs.work/(uuid.uuid4().hex+"-gate-cycles"),Path(executable).with_name("gguf-gate-cycles"),block=block,expert_ids=expert_ids,
                max_cycles_per_row=max_cycles_per_row,templates_per_group=templates_per_group,weight_l2_penalty=weight_l2_penalty)
            bounded=copy.deepcopy(result)
            for expert in bounded["experts"]:
                expert.pop("cpu_input_encoded_hex",None);steps=expert.pop("cycles_per_row")
                expert["rows"]=len(steps);expert["sample_cycles_preview"]=expert.pop("sample_cycles")[:4]
            return bounded

    @server.tool(annotations=compute)
    def model_export_gate_cycles(cycle_recording: str) -> dict[str, Any]:
        """Export a typed exact_gate_cycles plan into one independent COW full GGUF. Independently reconstruct protected Q8_K inputs,check every16-code group integer constraint,all scale bytes,and saved protected product pairs before cloning. Source/geometry/owned artifacts/whole protected-file bytes verified,<=16MiB gate payload. No adapter or added parameters. Exact protection applies only to the two declared CPU inputs;Metal,decode,free answers and generalization need testing."""
        path=Path(cycle_recording).expanduser()
        if not path.is_absolute():path=jobs.work/path
        path=path.resolve(strict=True)
        if (not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file()
                or path.suffix!=".json" or path.stat().st_size>2*1024**2):raise ValueError("Use a cycle JSON inside configured roots")
        recorded=json.loads(path.read_text());artifact_model(recorded["source"]);artifact_model(recorded["target"])
        result=export_gate_cycles(path,jobs.work/(uuid.uuid4().hex+"-cycle-weights.gguf"))
        recording=jobs.work/(uuid.uuid4().hex+"-cycle-export.json");result["recording_file"]=str(recording)
        with recording.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
        return result

    @server.tool(annotations=compute)
    def model_plan_bounded_gate_cycles(file: str, target_file: str, initial_cycle_recording: str,
            protected_trace_files: list[str], edit_trace_files: list[str], block: int, expert_ids: list[int],
            max_cycles_per_row: int = 256, templates_per_group: int = 256, weight_l2_penalty: float = .0001) -> dict[str, Any]:
        """Continue a verified v1 gate plan using primitive four-code directions of magnitude1or2 in the same scalegroup. Source original,initial recording and target remain distinct;four normalized inputs must match initialization. <=4original experts,256newcycles/row,256templates/group,32MiB helper input/16MiB artifacts. Verify source/init/final CPU protected products bitwise and record template truncation,objectives,codes and coordinates. Metal is decoded-F32 reference;no Metal/full-model execution or quality guarantee. Export only with model_export_bounded_gate_cycles."""
        source=artifact_model(file);target=artifact_model(target_file)
        def owned(name,suffix):
            path=Path(name).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file() or path.suffix!=suffix:
                raise ValueError("Use initial JSON and source traces inside configured roots")
            return path
        initial=owned(initial_cycle_recording,".json")
        if initial.stat().st_size>2*1024**2:raise ValueError("Initial cycle JSON exceeds2 MiB")
        if len(protected_trace_files)!=2 or len(edit_trace_files)!=2:raise ValueError("Supply exactly two protected CPU and CPU/Metal edit traces")
        executable=shutil.which(jobs.native) if jobs.native else None
        if not executable:raise ValueError("Configure gguf-trace first")
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):raise ValueError("Wait for running traces before planning cycles")
            result=plan_bounded_gate_cycles(source,target,initial,[owned(p,".jsonl") for p in protected_trace_files],[owned(p,".jsonl") for p in edit_trace_files],
                jobs.work/(uuid.uuid4().hex+"-bounded-gate-cycles"),Path(executable).with_name("gguf-gate-bounded-cycles"),block=block,expert_ids=expert_ids,
                max_cycles_per_row=max_cycles_per_row,templates_per_group=templates_per_group,weight_l2_penalty=weight_l2_penalty)
            bounded=copy.deepcopy(result)
            for expert in bounded["experts"]:
                expert.pop("cpu_input_encoded_hex",None);expert["rows"]=len(expert.pop("cycles_per_row"))
                for key in ("row_objective_initial","row_objective_final","row_accepted_objective_gains"):
                    expert[key+"_sum"]=sum(expert.pop(key))
                expert["sample_cycles_preview"]=expert.pop("sample_cycles")[:4]
            return bounded

    @server.tool(annotations=compute)
    def model_export_bounded_gate_cycles(cycle_recording: str) -> dict[str, Any]:
        """Export only bounded_gate_cycles/algorithmv2 with separate verified initialization. Reconstruct Q8_K independently;validate every initial/final integer constraint,original scales,owned payloads,primitive templates and saved source/init/final native productbits. One full original-layout COW GGUF,allprotectedbytes audited,<=16MiB replacements,noadapter/addedparameters. Native/complete-answer/Metal/generalization tests remain separate from these two CPU constraints."""
        path=Path(cycle_recording).expanduser()
        if not path.is_absolute():path=jobs.work/path
        path=path.resolve(strict=True)
        if (not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file()
                or path.suffix!=".json" or path.stat().st_size>2*1024**2):raise ValueError("Use a bounded cycle JSON inside configured roots")
        recorded=json.loads(path.read_text());artifact_model(recorded["source"]);artifact_model(recorded["target"])
        initial=Path(recorded["initial_cycle_recording"]).resolve(strict=True)
        if not any(initial.is_relative_to(root) for root in (model_root,jobs.work)):raise ValueError("Initialization must be inside configured roots")
        result=export_bounded_gate_cycles(path,jobs.work/(uuid.uuid4().hex+"-bounded-cycle-weights.gguf"))
        file=jobs.work/(uuid.uuid4().hex+"-bounded-cycle-export.json");result["recording_file"]=str(file)
        with file.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
        return result

    @server.tool(annotations=compute)
    def model_plan_multi_gate_cycles(file: str, target_file: str, protected_trace_files: list[str],
            objective_traces: list[dict[str,Any]], block: int, expert_ids: list[int],
            max_cycles_per_row: int = 256, templates_per_group: int = 256, weight_l2_penalty: float = .0001) -> dict[str,Any]:
        """Plan existing Q3_K codes from original source with exactly two protected CPU inputs and1..8explicit objective_traces. Each object has trace_file,backend(cpu/metal),reference(source/target),weight(0..16,exclusive0). Fully validate completed source fixed-prefix recordings including saved replay,fit only epoch1prefill. <=4routed original experts,256cycles/row,256templates/group,32MiB helper input,16MiB artifacts,128MiB native RSS. Preserve original scales and both protectedCPU native products bitwise. Metal fit is a decoded-F32 reference,not native execution;full-answer validation separate. Returns bounded preview and typed recording;no model export/added parameters."""
        source=artifact_model(file);target=artifact_model(target_file)
        def owned(name,suffix):
            path=Path(name).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file() or path.suffix!=suffix:
                raise ValueError("Use source recordings inside configured roots")
            return path
        if len(protected_trace_files)!=2 or not 1<=len(objective_traces)<=8:raise ValueError("Supply two protected CPU traces and1..8objectives")
        rows=[]
        for row in objective_traces:
            if not isinstance(row,dict) or set(row)!={"trace_file","backend","reference","weight"}:raise ValueError("Each objective requires trace_file,backend,reference,weight")
            rows.append({**row,"trace_file":str(owned(row["trace_file"],".jsonl"))})
        executable=shutil.which(jobs.native) if jobs.native else None
        if not executable:raise ValueError("Configure gguf-trace first")
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):raise ValueError("Wait for running traces before planning cycles")
            result=plan_multi_gate_cycles(source,target,[owned(p,".jsonl") for p in protected_trace_files],rows,
                jobs.work/(uuid.uuid4().hex+"-multi-gate-cycles"),Path(executable).with_name("gguf-gate-multi-cycles"),block=block,expert_ids=expert_ids,
                max_cycles_per_row=max_cycles_per_row,templates_per_group=templates_per_group,weight_l2_penalty=weight_l2_penalty)
            bounded=copy.deepcopy(result)
            for expert in bounded["experts"]:
                expert.pop("cpu_input_encoded_hex",None);expert["rows"]=len(expert.pop("cycles_per_row"))
                for key in ("row_objective_original","row_objective_final","row_accepted_objective_gains"):
                    expert[key+"_sum"]=sum(expert.pop(key))
                expert["sample_cycles_preview"]=expert.pop("sample_cycles")[:4]
            return bounded

    @server.tool(annotations=compute)
    def model_export_multi_gate_cycles(cycle_recording: str) -> dict[str,Any]:
        """Publish only typed multi_context_gate_cycles/v3 from original codes. Independently reread complete source traces,owned input bytes,CPU Q8_K encoding,every primitive template/original scale/integer group,protectednative productpairs,source-reference products andallrowobjectives. One original-layout COW GGUF,<=16MiB selected gates,noadapter/addedparameters. Exact protection is limited to two declared CPU prefills;Metal/full-answer/extraction/efficiency require separate verification."""
        path=Path(cycle_recording).expanduser()
        if not path.is_absolute():path=jobs.work/path
        path=path.resolve(strict=True)
        if (not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file()
                or path.suffix!=".json" or path.stat().st_size>2*1024**2):raise ValueError("Use a multi-context cycle JSON inside configured roots")
        body=json.loads(path.read_text());artifact_model(body["source"]);artifact_model(body["target"])
        for binding in body.get("trace_inputs",[]):
            trace=Path(binding["trace"]).resolve(strict=True)
            if not any(trace.is_relative_to(root) for root in (model_root,jobs.work)):raise ValueError("Source traces must be inside configured roots")
        result=export_multi_gate_cycles(path,jobs.work/(uuid.uuid4().hex+"-multi-cycle-weights.gguf"))
        recording=jobs.work/(uuid.uuid4().hex+"-multi-cycle-export.json");result["recording_file"]=str(recording)
        with recording.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
        return result

    def composition_parent(name):
        path=Path(name).expanduser()
        if not path.is_absolute():path=jobs.work/path
        path=path.resolve(strict=True)
        if (not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file()
                or path.suffix!=".json" or path.stat().st_size>2*1024**2):raise ValueError("Use parent plan JSON inside configured roots")
        body=json.loads(path.read_text());artifact_model(body["source"]);artifact_model(body["target"])
        for binding in body.get("trace_inputs",[]):
            trace=Path(binding["trace"]).resolve(strict=True)
            if not any(trace.is_relative_to(root) for root in (model_root,jobs.work)):raise ValueError("Parent source traces must be inside configured roots")
        return path

    @server.tool(annotations=compute)
    def model_plan_gate_row_composition(base_cycle_recording: str, donor_cycle_recording: str,
            donor_row_ranges: dict[str,list[list[int]]]) -> dict[str,Any]:
        """Compose whole existing Q3_K gate rows from two independently verified multi-context plans. Both must have identical original source,geometry,expert IDs and two protected CPU inputs. donor_row_ranges names EVERY original expert ID with ordered disjoint[start,stop)intervals,<=160 per expert;empty lists keep all base rows. All other rows stay from base. <=16MiB owned matrices,eight-row preview;no fitting/native/model processes. Records exact row provenance and rechecks original scales and both CPU integer products. No inherited optimizer-quality claim;native CPU/Metal/full-answer validation remains pending."""
        base=composition_parent(base_cycle_recording);donor=composition_parent(donor_cycle_recording)
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):raise ValueError("Wait for running traces before composing rows")
            return plan_gate_row_composition(base,donor,donor_row_ranges,jobs.work/(uuid.uuid4().hex+"-gate-row-composition"))

    @server.tool(annotations=compute)
    def model_export_gate_row_composition(composition_recording: str) -> dict[str,Any]:
        """Export ONLY gate_row_composition/whole_row_multi_gate_q3_v1. Revalidate both original multi-context parent plans and identical protected CPU inputs;reconstruct every row's declared base/donor provenance,all original scales,integer constraints and owned matrix hashes BEFORE COW. Audit the entire GGUF;no adapter/added parameters. Same full logical size. Native effects,complete answers,sufficiency and real cost remain unproven."""
        path=Path(composition_recording).expanduser()
        if not path.is_absolute():path=jobs.work/path
        path=path.resolve(strict=True)
        if (not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file()
                or path.suffix!=".json" or path.stat().st_size>2*1024**2):raise ValueError("Use composition JSON inside configured roots")
        body=json.loads(path.read_text());composition_parent(body["base_cycle_recording"]);composition_parent(body["donor_cycle_recording"])
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):raise ValueError("Wait for running traces before exporting rows")
            result=export_gate_row_composition(path,jobs.work/(uuid.uuid4().hex+"-row-composed-weights.gguf"))
        recording=jobs.work/(uuid.uuid4().hex+"-row-composition-export.json");result["recording_file"]=str(recording)
        with recording.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
        return result

    @server.tool(annotations=compute)
    def model_export_gate_optimization(optimization_recording: str, allow_numeric_failure: bool = False,
            diagnostic_reason: str | None = None) -> dict[str, Any]:
        """Export a standalone same-type GGUF from an explicit discrete_gate_optimization artifact, never by relabeling a linear probe. Requires completed bounded original-layout Qwen2MoE codes, original shared scales, source/adapter/artifact hashes and full protected-byte COW audit. Default requires numeric gates passed. For a separately declared functional investigation, allow_numeric_failure=True AND diagnostic_reason permit a failed fit while retaining numeric_gates_passed=False in the manifest. This is an experimental candidate, not a promotion; complete-answer/preservation/final tests remain separate. No source overwrite, new parameters, requantization or full-copy fallback."""
        path=Path(optimization_recording).expanduser()
        if not path.is_absolute():path=jobs.work/path
        path=path.resolve(strict=True)
        if (not any(path.is_relative_to(root) for root in (model_root,jobs.work)) or not path.is_file()
                or path.suffix!=".json" or path.stat().st_size>2*1024**2):raise ValueError("Use bounded optimization JSON inside configured roots")
        body=json.loads(path.read_text());artifact_model(body["source"]);artifact_model(body["adapter"])
        files=[Path(body["initial_probe"]).resolve(strict=True),*(Path(e["artifacts"]["merged"]).resolve(strict=True) for e in body["experts"])]
        if any(not p.is_file() or not any(p.is_relative_to(root) for root in (model_root,jobs.work)) for p in files):
            raise ValueError("Optimization probe/matrices must be inside configured roots")
        result=export_gate_optimization(path,jobs.work/(uuid.uuid4().hex+"-optimized-gate-weights.gguf"),allow_numeric_failure,diagnostic_reason)
        recording=jobs.work/(uuid.uuid4().hex+"-optimized-gate-export.json");result["recording_file"]=str(recording)
        recording.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        return result

    def clean(value: Any) -> Any:
        from .cli import safe_json
        return safe_json(value)

    def adapter_paths(files: list[str] | None) -> list[str]:
        if files is None: return []
        if len(files) > 4: raise ValueError("Use at most four adapters")
        result = []
        for file in files:
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or path.suffix.lower() != ".gguf" or not any(path.is_relative_to(root) for root in (model_root, jobs.work)):
                raise ValueError("Adapter must be a GGUF inside the configured model/work roots")
            result.append(str(path))
        return result

    @server.tool(annotations=read_only)
    def model_inspect(file: str) -> dict[str, Any]:
        """Read architecture, sizes and tensor types without running the model or reading all weights."""
        with GGUF(model_path(file)) as model:
            return clean(model.inspect())

    @server.tool(annotations=read_only)
    def model_metadata(file: str, limit: int = 40) -> dict[str, Any]:
        """Bounded previews of GGUF metadata; large arrays are not expanded."""
        with GGUF(model_path(file)) as model:
            return clean(model.metadata(limit))

    @server.tool(annotations=read_only)
    def model_tensors(file: str, pattern: str = "", offset: int = 0, limit: int = 50) -> dict[str, Any]:
        """Page through the weight directory with a tensor-name substring filter."""
        with GGUF(model_path(file)) as model:
            return clean(model.tensors(pattern, offset, limit))

    @server.tool(annotations=read_only)
    def tensor_read(file: str, name: str, start: int = 0, count: int = 16) -> dict[str, Any]:
        """Read a small decoded scalar sample or explicitly labelled raw quantization blocks."""
        with GGUF(model_path(file)) as model:
            return clean(model.read_tensor(name, start, count))

    @server.tool(annotations=read_only)
    def model_validate(file: str) -> dict[str, Any]:
        """Check known tensor sizes, offsets, overlaps and truncation. This does not test model quality."""
        with GGUF(model_path(file)) as model:
            return clean(model.validate())

    @server.tool(annotations=read_only)
    def model_hash(file: str) -> dict[str, Any]:
        """Compute SHA-256 by reading ALL file bytes sequentially. Can be slow for a huge model."""
        with GGUF(model_path(file)) as model:
            return {"file": file, "sha256": model.fingerprint()}

    @server.tool(annotations=compute)
    def model_export_gate_lora(file: str, block: int, key_vectors: dict[str,list[float]],
                               gate_deltas: dict[str,list[float]]) -> dict[str, Any]:
        """Save explicit rank-one expert gate weight edits as a base+LoRA composition, not a standalone model. Full original-layout Qwen2MoE only, <=64 experts, adapter <=32 MiB. For each original expert ID, delta_W=gate_delta*key_vector^T; all others are zero. Keys/deltas must select the same IDs and contain complete finite vectors within +/-16. Applies on every routed use. Test full answers and preservation after reload."""
        maps = []
        for vectors in (key_vectors,gate_deltas):
            if any(not key.isascii() or not key.isdecimal() for key in vectors):
                raise ValueError("Use decimal original expert IDs")
            mapped = {int(key):vector for key,vector in vectors.items()}
            if len(mapped) != len(vectors):raise ValueError("Duplicate original expert ID")
            maps.append(mapped)
        return export_gate_lora(model_path(file),jobs.work/(uuid.uuid4().hex+"-gate-lora.gguf"),block,*maps)

    @server.tool(annotations=compute)
    def model_export_gate_activation(file: str, adapter_file: str, activation: str = "relu") -> dict[str, Any]:
        """Persist B*relu(Ax) or a linear control, copying both rank-one expert matrices bit for bit. Full original-layout Qwen2MoE final block only. This is a new gate_key format requiring the project runtime and original full base, not a merge into LoRA weights or compression. Re-export verifies the base SHA256 and binds its current file identity; do this again after moving the base. trace/debug/lab adapters accept the resulting file. Test complete free answers and preservation before promotion."""
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):
                raise ValueError("Wait for or cancel the running trace before exporting gate activation")
            return export_gate_activation(model_path(file), artifact_model(adapter_file),
                jobs.work/(uuid.uuid4().hex+"-gate-activation.gguf"), activation)

    @server.tool(annotations=compute)
    def model_refit_gate_keys(file: str, adapter_file: str, block: int, edit_job_ids: list[str],
                              preserve_job_ids: list[str], preserve_decode_job_ids: list[str] | None = None,
                              ridge_grid: list[float] | None = None, tolerance: float = 1e-5,
                              edit_trace_files: list[str] | None = None, preserve_trace_files: list[str] | None = None,
                              preserve_decode_trace_files: list[str] | None = None,
                              max_input_bytes: int = 67108864,max_captured_states: int = 1024) -> dict[str, Any]:
        """Refit rank-one gate activation keys A while preserving B bit for bit. Uses completed unadapted single-row final-block trajectories with ffn_norm-N and ffn_moe_topk-N saved fully. Job IDs and existing trace_files inside configured roots can be combined, <=72 roles, <=64 MiB unique JSONL/sidecar inputs, <=1024 unique captured states and <=256 distinct constraints/expert; optional budgets can only lower these caps. Repeated paths are read once and retain each semantic role. Edit inputs retain the old adapter's prefill response; protected inputs target zero on routed states; preserve_decode inputs target decode only. First ridge passing F32 constraints. Supply development data only; split labels are caller supplied. Saves adapter/full audit, returns bounded response samples. Full-answer regression tests remain required."""
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):
                raise ValueError("Wait for or cancel the running trace before fitting gate keys")
            groups=[(edit_job_ids,edit_trace_files),(preserve_job_ids,preserve_trace_files),
                    (preserve_decode_job_ids or [],preserve_decode_trace_files)]
            if sum(len(ids)+len(files or []) for ids,files in groups)>72:raise ValueError("Use at most 72 trajectory roles")
            resolved=[]
            for ids,files in groups:
                paths=[jobs.trace_path(j) for j in ids]
                for name in files or []:
                    path=Path(name).expanduser()
                    if not path.is_absolute():path=jobs.work/path
                    path=path.resolve(strict=True)
                    if (not path.is_file() or path.suffix!=".jsonl"
                            or not any(path.is_relative_to(root) for root in (model_root,jobs.work))):
                        raise ValueError("Use .jsonl trajectories inside configured roots")
                    paths.append(path)
                resolved.append(paths)
            result=fit_gate_keys(model_path(file),artifact_model(adapter_file),jobs.work/(uuid.uuid4().hex+"-gate-keys.gguf"),
                                 block,*resolved,ridge_grid=tuple(ridge_grid) if ridge_grid is not None else (1e-6,1e-8,1e-10),
                                 tolerance=tolerance,max_input_bytes=max_input_bytes,max_captured_states=max_captured_states)
            recording=jobs.work/(uuid.uuid4().hex+"-gate-key-fit.json");result["fit_recording_file"]=str(recording)
            with recording.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
            bounded=copy.deepcopy(result)
            inputs=bounded.pop("trace_inputs");bounded["trace_input_count"]=len(inputs);bounded["trace_input_preview"]=inputs[:8]
            for entry in bounded["experts"].values():
                if "responses" in entry:
                    values=entry.pop("responses");entry["response_count"]=len(values);entry["response_preview"]=values[:16]
            return bounded

    @server.tool(annotations=compute)
    def trace_start(file: str, prompt: str, n_predict: int = 8, ctx_size: int = 512,
                    gpu_layers: int = 0, threads: int = 4, filters: list[str] | None = None,
                    max_events: int = 256, max_tensor_bytes: int = 65536,
                    samples: int = 8, timeout_seconds: int = 120,
                    save_tensor_data: bool = False, max_total_bytes: int = 16777216,
                    adapters: list[str] | None = None, audit_routing: bool = False,
                    replay_text: str | None = None, save_logits: bool = False,
                    replay_token_ids: list[int] | None = None, no_trace: bool = False,
                    defer_routing_capture: bool = False,
                    route_guard_mode: str = "immediate") -> dict[str, Any]:
        """Start inference and return a job ID. For controlled decode,supply1..64replay_token_ids with n_predict=0,or replay_text;save_logits records every prediction. no_trace disables observation for a paired control(requires save_tensor_data=False). defer_routing_capture selects the separate sibling gguf-trace-deferred and snapshots selected top-k IDs after their first expert matmul,so the router group can remain fused. Passive original-layout Qwen2MoE only,no adapters/guards,<=64token routing batches;both observer/control must request the same mode. This mode still needs measured observer validation. audit_routing activates the route guard for an original model. route_guard_mode="post_router" selects sibling gguf-trace-postrouter and checks original IDs after the complete router, before local indexing/expert products; missing coverage exits the passive worker with an error. Default "immediate" preserves the legacy guard. No adapters/interactive/deferred mode in post_router. Match the requested mode in controls; transparency needs measured validation. Capture limits do not bound model RAM."""
        source = model_path(file)
        with GGUF(source) as model:
            check = model.validate()
            if not check.get("ok"):
                raise ValueError(f"GGUF structural validation failed: {check.get('errors')}")
        return jobs.start(source, prompt, timeout_seconds=timeout_seconds, n_predict=n_predict,
                          ctx_size=ctx_size, gpu_layers=gpu_layers, threads=threads, filters=filters,
                          max_events=max_events, max_tensor_bytes=max_tensor_bytes, samples=samples,
                          save_tensor_data=save_tensor_data, max_total_bytes=max_total_bytes, adapters=adapter_paths(adapters), audit_routing=audit_routing,
                          replay_text=replay_text, save_logits=save_logits,
                          replay_token_ids=replay_token_ids, no_trace=no_trace,defer_routing_capture=defer_routing_capture,
                          route_guard_mode=route_guard_mode)

    @server.tool(annotations=read_only)
    def job_status(job_id: str) -> dict[str, Any]:
        """Get state, trace location, return code and the last 8 KiB of native diagnostics."""
        return jobs.status(job_id)

    @server.tool(annotations=compute)
    def model_continue_token_prefix(file: str, prompt: str, token_prefix: list[int], request_id: str,
            max_suffix_tokens: int = 64, ctx_size: int = 512, gpu_layers: int = 0,
            threads: int = 4, tracing: bool = True, timeout_seconds: int = 600) -> dict[str, Any]:
        """Start exact nonterminal token-prefix conditioning then greedy continuation in ONE existing interactive native context. Original raw prompt is unchanged; prefix IDs are forced through token pauses, not appended/retokenized text.0..64 prefix IDs,1..64 suffix tokens,combined logits<=64MiB; dense Llama/Qwen2<=4GiB,ctx16..4096. No adapters/activation/weight edits/training. Uses existing native binary without rebuild. request_id1..64 ASCII letters/digits/-/_ is idempotent for identical unchanged inputs, including completed retries; changed reuse refuses. Poll job_status.continuation.state until completed, not just native state; then read its immutable hashed receipt. External debug_step is disabled for managed jobs; job_cancel still stops them. Final receipt verifies forced IDs, actual greedy suffix/full finite rows, source/snapshots and native positions, including any unused final interactive row. Forced tokens are not model successes. Native prompt/context limits and timeout still apply; capture limits do not bound model RAM."""
        return clean(continuations.start(model_path(file), prompt, token_prefix, request_id,
            max_suffix_tokens=max_suffix_tokens, ctx_size=ctx_size, gpu_layers=gpu_layers,
            threads=threads, tracing=tracing, timeout_seconds=timeout_seconds))

    @server.tool(annotations=compute)
    def debug_start(file: str, prompt: str, max_steps: int = 32, ctx_size: int = 512,
                    gpu_layers: int = 0, threads: int = 4, filters: list[str] | None = None,
                    max_events: int = 4096, max_tensor_bytes: int = 65536,
                    max_total_bytes: int = 16777216, timeout_seconds: int = 600,
                    breakpoints: list[str] | None = None, save_logits: bool = False,
                    adapters: list[str] | None = None, audit_routing: bool = False,
                    stop_at_eog: bool = False, route_guard_mode: str = "immediate") -> dict[str, Any]:
        """Pause at graph breakpoints and token boundaries. post_router_live selects an isolated guarded collector, activates original-ID auditing, and allows exact ffn_moe_up/gate/down-BLOCK breakpoints. Default live pause is the last block gate; default live capture is original routing. debug_weight_view reads weights/input/output at the same paused process; debug_modify changes activations, not persisted weights. Transparency/latency require measured validation. Legacy immediate keeps substring breakpoints. Node pauses use debug_continue; token pauses use debug_step. stop_at_eog ends on a selected EOG. Timeout includes pauses."""
        source = model_path(file)
        with GGUF(source) as model:
            if not model.validate()["ok"]:
                raise ValueError("GGUF structural validation failed")
            if route_guard_mode == "post_router_live":
                from .live_guard import defaults
                if model._meta_scalar("debugger.path.schema") is not None:
                    raise ValueError("Use path_model_debug_start for guarded path models")
                breakpoints, filters = defaults(model, breakpoints, filters)
                audit_routing = True
            weight_directory.remember(source,model)
        return jobs.start(source, prompt, timeout_seconds=timeout_seconds, interactive=True,
                          breakpoints=breakpoints,
                          save_logits=save_logits, stop_at_eog=stop_at_eog,
                          n_predict=max_steps, ctx_size=ctx_size, gpu_layers=gpu_layers,
                          threads=threads, filters=filters, max_events=max_events,
                          max_tensor_bytes=max_tensor_bytes, max_total_bytes=max_total_bytes,
                          save_tensor_data=True, adapters=adapter_paths(adapters), audit_routing=audit_routing,
                          route_guard_mode=route_guard_mode)

    @server.tool(annotations=compute)
    def debug_step(job_id: str, expected_step: int, token_id: int | None = None) -> dict[str, Any]:
        """Advance one token from a token pause. Omit token_id for greedy selection or force an ID. Only identical retained requests retry without another token; a changed token for a consumed step is an error. command_receipt confirms submission; poll job_status for the next pause. Use job_cancel to release the model."""
        return jobs.step(job_id, expected_step, token_id)

    @server.tool(annotations=compute)
    def debug_continue(job_id: str, expected_pause: int, until_token: bool = False) -> dict[str, Any]:
        """Resume the current node pause. until_token skips remaining breakpoints for this prediction. An identical retained request returns its submission receipt without resending. Different commands on consumed pauses raise an error; use the current pause_id."""
        return jobs.node_command(job_id, expected_pause, until_token=until_token)

    @server.tool(annotations=compute)
    def debug_modify(job_id: str, expected_pause: int, factor: float, expert_slot: int | None = None,
                     expert_ids: list[int] | None = None,
                     channel_ranges: list[list[int]] | None = None) -> dict[str, Any]:
        """Scale a current paused F32 matrix output. channel_ranges selects <=32 disjoint [start,stop) intervals; omit for the full output axis. Combine with expert_slot or original expert_ids. Every edit uses native pause/epoch/tensor checks. Only identical retained retries are accepted; conflicting or inspection-consumed pause IDs raise errors. command_receipt confirms submission, not application: inspect edit_result/edit_error at the next pause. Applied edits retain before/after snapshots; unselected IDs report a skipped edit."""
        return jobs.node_command(job_id,expected_pause,factor=factor,expert_slot=expert_slot,expert_ids=expert_ids,channel_ranges=channel_ranges)

    @server.tool(annotations=read_only)
    def debug_compare(reference_job_id: str, candidate_job_id: str) -> dict[str, Any]:
        """Compare full saved logits of two completed sessions with matching input tokens and configuration. Enable save_logits at debug_start and force the same token IDs in both sessions. Reports logit changes after recorded edits."""
        return clean(compare_runs(jobs.trace_path(reference_job_id), [jobs.trace_path(candidate_job_id)]))

    @server.tool(annotations=read_only)
    def debug_compare_observation(observed_job_id: str, control_job_id: str) -> dict[str, Any]:
        """Compare all logits at every fixed-token step, tracing on versus off. Requires identical model/adapter identities, tokenizer, input IDs and runtime configuration, and no activation edits. Returns per-step maximum/mean/RMS change and both argmax IDs. This isolates observation overhead; it does not judge answer correctness."""
        return clean(compare_observation(jobs.trace_path(observed_job_id), jobs.trace_path(control_job_id)))

    @server.tool(annotations=compute)
    def debug_weight_view(job_id: str, expected_pause: int | None = None, expert_id: int | None = None,
                          token_row: int | None = None, row_start: int = 0, row_count: int = 1,
                          column_start: int = 0, column_count: int = 32) -> dict[str, Any]:
        """Immediately inspect a live paused MUL_MAT/MUL_MAT_ID: <=4 weight rows x <=128 columns, decoded even for quantized weights, selected input values, actual output and ranked decoded-weight*F32-input products. Defaults to the last token row and first routed expert; expert_id is ORIGINAL, including compact maps. No model reload or weight mutation; <=64 KiB read/derived operand budget charged to session capture. On supported CPU types, cpu_reference recomputes the pinned type-trait input quantization and dot, with effective input, recorded encoded operand and residual against actual output; it is not captured private workspace or an exact-kernel guarantee. Metal explicitly marks this CPU reference inapplicable. pause_id/current_pause_id are the currently available control cursor only while that activation snapshot is current; snapshot_pause_id retains its original response pause. Cached historical snapshots return a null control cursor. Repeating an explicit old pause reads its immutable cached snapshot without advancing the model. Scalar products are numerical references, not causal attribution. Maps source tensor/row/quantization-block offsets through a cached GGUF directory. Complete recordings retain operands and label activation edits."""
        started=time.monotonic()
        result=jobs.weight_view(job_id,expected_pause=expected_pause,expert_id=expert_id,token_row=token_row,
                               row_start=row_start,row_count=row_count,column_start=column_start,column_count=column_count)
        from .traces import iter_events
        run=next(iter_events(jobs.trace_path(job_id)))
        result["file_mapping"]=weight_directory.locate(run,result["weight_view"],artifact_model)
        result["tool_elapsed_ms"]=(time.monotonic()-started)*1000
        recording=jobs.work/(job_id+"-"+str(result["weight_view"]["request_pause"])+"-weight-view.json")
        result["weight_recording_file"]=str(recording)
        if not recording.exists():
            with recording.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
        return clean(result)

    @server.tool(annotations=compute)
    def trace_animation(job_id: str, reference_job_id: str | None = None,
                        max_events: int = 1000, serve: bool = True) -> dict[str, Any]:
        """Export an HTML recording with play/pause, timeline and edits. Returns a file path and, by default, a loopback preview_url that works while this MCP server is running. Optional completed reference adds logit comparisons. Event order is recorded; playback speed is chosen by the viewer."""
        reference = jobs.trace_path(reference_job_id) if reference_job_id is not None else None
        with preview_lock:
            if serve and len(previews) >= 16:
                raise ValueError("16 animation previews are already open; restart MCP or use serve=false")
            result = export_animation(jobs.trace_path(job_id), jobs.work / f"{uuid.uuid4().hex}.html",
                                      reference, max_events)
            if serve:
                preview = animation_server(result["output"])
                previews.append(preview)
                threading.Thread(target=preview.serve_forever, daemon=True).start()
                result["preview_url"] = f"http://127.0.0.1:{preview.server_port}/replay"
            return result

    @server.tool(annotations=compute)
    def export_ffn_block(job_id: str, file: str, graph_epoch: int, block: int,
                         output_tokens: list[int] | None = None) -> dict[str, Any]:
        """Export a complete single-row Qwen2MoE FFN from prefill or decode, without adapters. Requires full named FFN stages. Optional <=32 output_tokens adds the final-block residual, norm and selected real head rows; capture l_out/result_norm and save full logits. gguf-ffn-replay recomputes from ffn_inp, using references only for comparison. No attention or text generation."""
        return write_ffn_bundle(jobs.trace_path(job_id), model_path(file),
                                jobs.work / f"{uuid.uuid4().hex}.gguf", graph_epoch, block,output_tokens)

    @server.tool(annotations=compute)
    def ffn_replay(bundle_file: str, backend: str = "CPU", gate_scale: float = 1.0,
                   expert_ids: list[int] | None = None, gate_deltas: dict[str,list[float]] | None = None,
                   margin_pairs: list[list[int]] | None = None, record_gate_products: bool = False) -> dict[str, Any]:
        """Recompute a single-row FFN from ffn_inp on CPU/MTL0 and save a distinct JSON report. expert_ids limits scaling to original identities; absent IDs are unreached. gate_deltas maps original IDs to complete additive gate vectors after scaling, <=16384 components within +/-16. Optional <=2 margin_pairs from saved head rows return continuous decoded-weight gradient summaries; validate with finite differences on the quantized graph. record_gate_products saves actual recomputed gate vectors and normalized input, with a separately labeled CPU type-trait input reference. Full vectors and request are in recording_file. Bundle <=128 MiB, timeout 60s. No persistent weight edit or full text generation."""
        bundle = artifact_model(bundle_file)
        executable = shutil.which(jobs.native) if jobs.native else None
        if not executable:
            raise ValueError("Configure the native gguf-trace executable first")
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):
                raise ValueError("Wait for or cancel the running trace before FFN replay")
            result = replay_ffn_bundle(bundle,Path(executable).with_name("gguf-ffn-replay"),backend,gate_scale,
                                       expert_ids=expert_ids,gate_deltas=gate_deltas,margin_pairs=margin_pairs,
                                       record_gate_products=record_gate_products)
            recording = jobs.work / (uuid.uuid4().hex + "-ffn-replay.json")
            result.update(recording_file=str(recording))
            with recording.open("x") as handle:
                json.dump(result,handle,indent=2,allow_nan=False)
                handle.write("\n")
            bounded = copy.deepcopy(result)
            for direction in bounded.get("margin_directions",[]):
                for expert in direction["experts"]:
                    vector = expert.pop("values")
                    expert["components"] = len(vector)
                    expert["top_components"] = [{"index":i,"value":vector[i]} for i in
                                                sorted(range(len(vector)),key=lambda i:abs(vector[i]),reverse=True)[:8]]
            if "gate_deltas" in bounded["local_edit_request"]:
                bounded["local_edit_request"]["gate_deltas"] = {
                    key:{"components":len(vector),"values_in":"recording_file"}
                    for key,vector in bounded["local_edit_request"]["gate_deltas"].items()}
            if bounded.get("gate_products") is not None:
                bounded["gate_products"] = {"values_in":"recording_file",
                    "input_components":len(result["gate_products"]["normalized_input"]),
                    "expert_components":{str(e["expert_id"]):len(e["values"]) for e in result["gate_products"]["experts"]},
                    "cpu_reference_applicable":result["gate_products"]["cpu_reference"]["applicable"]}
            return bounded

    @server.tool(annotations=compute)
    def ffn_compare_gate_weights(bundle_file: str, candidate_file: str, expert_ids: list[int],
            margin_pairs: list[list[int]], backend: str = "CPU", probe_top_row: bool = True,
            row_ranges: dict[str,list[list[int]]] | None = None) -> dict[str, Any]:
        """Measure <=4 original gate-expert matrix changes through a fixed-input final FFN on CPU/MTL0. Optional row_ranges names EVERY expert with <=160 ordered disjoint [start,stop) ranges: only those rows retain candidate codes; others retain original bundle weights, matching model_export_gate_probe semantics. Read selected same-type F32/F16/Q3_K matrices from candidate_file; all other weights/input come from the bundle. Hash selected/applied matrices and verify every protected bundle byte. Two native replays give selected-logit margins and surrogate rankings. Optionally a third restores the top-ranked complete row and measures its causal effect. <=2 margin pairs,128 MiB bundle,16 MiB changed matrices; temporary COW requires Darwin and is removed after recording. Full vectors are in recording_file. This does not certify other candidate weights, full answers, extraction, or single-scalar causality."""
        bundle=artifact_model(bundle_file);candidate=artifact_model(candidate_file)
        executable=shutil.which(jobs.native) if jobs.native else None
        if not executable:raise ValueError("Configure gguf-trace first")
        with jobs.lock:
            if any(job["process"].poll() is None for job in jobs.jobs.values()):
                raise ValueError("Wait for or cancel the running trace before FFN weight diagnosis")
            result=compare_ffn_gate_weights(bundle,candidate,Path(executable).with_name("gguf-ffn-replay"),
                backend=backend,expert_ids=expert_ids,margin_pairs=margin_pairs,probe_top_row=probe_top_row,row_ranges=row_ranges)
            recording=jobs.work/(uuid.uuid4().hex+"-ffn-gate-weights.json")
            result["recording_file"]=str(recording)
            with recording.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
            bounded=copy.deepcopy(result)
            def preview(value):
                return {key:value[key] for key in ("backend","physical_buffer","same_route","selected_expert_ids","projection","stages","elapsed_seconds")}
            bounded["baseline"]=preview(result["baseline"])
            bounded["candidate_replay"]=preview(result["candidate_replay"])
            if result["row_probe"] is not None:bounded["row_probe"]["replay"]=preview(result["row_probe"]["replay"])
            return bounded

    @server.tool(annotations=compute)
    def path_model_export(job_ids: list[str], file: str, materialize: bool = False, runtime_only: bool = False,
                          initial_file: str | None = None) -> dict[str, Any]:
        """Copy observed Qwen2MoE experts and the complete scaffold from 1..64 unadapted routing traces. initial_file retains an existing compact ID pool; all weights still come from file. Retain correction adapters separately. Optional materialize creates a guarded compatibility file. Plan storage before writing multiple GiB."""
        if materialize and runtime_only: raise ValueError("runtime_only already creates the guarded runtime")
        result = write_path_model([jobs.trace_path(job) for job in job_ids], model_path(file),
                                  jobs.work / f"{uuid.uuid4().hex}.gguf", runtime_only,
                                  artifact_model(initial_file) if initial_file is not None else None)
        if materialize:
            result["runtime"] = materialize_path_model(result["output"], jobs.work / f"{uuid.uuid4().hex}.gguf")
        return result

    @server.tool(annotations=read_only)
    def path_model_plan(job_ids: list[str], file: str, initial_file: str | None = None,
                        offset: int = 0, limit: int = 24) -> dict[str, Any]:
        """Account for observed route coverage and marginal expert bytes without copying weight payloads. Takes 1..64 complete traces, optionally starts from a compact ID pool. Adapted traces are analysis-only: keep adapters and collect unadapted export paths separately. No answer correctness or speed prediction. Block details are paged."""
        if not 0 <= offset <= 256 or not 1 <= limit <= 64: raise ValueError("Invalid block page")
        result = plan_path_model([jobs.trace_path(job) for job in job_ids], model_path(file),
                                 artifact_model(initial_file) if initial_file is not None else None)
        blocks = result.pop("blocks")
        result["available_work_bytes"] = shutil.disk_usage(jobs.work).free
        result["fits_new_compact_file"] = result["available_work_bytes"] >= result["planned_file_bytes"]+64*1024*1024
        result.update(blocks=blocks[offset:offset+limit], offset=offset, limit=limit,
                      total_blocks=len(blocks), has_more=offset+limit < len(blocks))
        return result

    @server.tool(annotations=compute)
    def path_model_trace_start(file: str, prompt: str, n_predict: int = 0, ctx_size: int = 512,
                               gpu_layers: int = 0, threads: int = 4, timeout_seconds: int = 600,
                               replay_token_ids: list[int] | None = None, save_logits: bool = True,
                               no_trace: bool = True, save_tensor_data: bool = False,
                               max_events: int = 4096, max_tensor_bytes: int = 65536,
                               max_total_bytes: int = 16777216,
                               filters: list[str] | None = None,
                               route_guard_mode: str = "post_router") -> dict[str, Any]:
        """Run a compact/materialized path without interaction. Fixed replay records each prediction; n_predict>0 generates greedily. post_router selects an isolated collector, validates original IDs after the complete Qwen2MoE router and before local indexing/expert products, and exits the worker on missing coverage. Capture caps never disable the guard. No adapters or breakpoints; speed/logit transparency needs measured validation for the configuration."""
        source = artifact_model(file)
        with GGUF(source) as model:
            compact = model._meta_scalar("general.architecture") == "qwen2moe_path"
            if (model._meta_scalar("debugger.path.schema") != "1" or
                    model._meta_scalar("debugger.path.runtime") != ("compact" if compact else "guarded-v1") or not model.validate()["complete"]):
                raise ValueError("Expected a compact or materialized path model with required route guard")
        return jobs.start(source, prompt, timeout_seconds=timeout_seconds, save_logits=save_logits,
                          n_predict=n_predict, ctx_size=ctx_size, gpu_layers=gpu_layers, threads=threads,
                          replay_token_ids=replay_token_ids, no_trace=no_trace, route_guard_mode=route_guard_mode,
                          filters=filters if filters is not None else ["ffn_moe_topk-"], max_events=max_events,
                          max_tensor_bytes=max_tensor_bytes, max_total_bytes=max_total_bytes,
                          save_tensor_data=save_tensor_data, require_path_guard=True, compact_path=compact)

    @server.tool(annotations=compute)
    def path_model_debug_start(file: str, prompt: str, max_steps: int = 32, ctx_size: int = 512,
                               gpu_layers: int = 0, threads: int = 4, timeout_seconds: int = 600,
                               max_events: int = 4096, max_tensor_bytes: int = 65536,
                               max_total_bytes: int = 16777216,
                               breakpoints: list[str] | None = None,
                               adapters: list[str] | None = None, filters: list[str] | None = None,
                               route_guard_mode: str = "immediate") -> dict[str, Any]:
        """Debug a compact/materialized path in configured roots. post_router_live uses pre-index original-ID guards and exact FFN product pauses; defaults to last-block gate plus original routing capture, without adapters. debug_weight_view retains original labels and maps compact local weight rows. Legacy immediate keeps previous substring breakpoint behavior. Rebuilds KV from prompt."""
        source = artifact_model(file)
        with GGUF(source) as model:
            compact = model._meta_scalar("general.architecture") == "qwen2moe_path"
            if (model._meta_scalar("debugger.path.schema") != "1" or
                    model._meta_scalar("debugger.path.runtime") != ("compact" if compact else "guarded-v1") or not model.validate()["complete"]):
                raise ValueError("Expected a compact or materialized path model with required route guard")
            if route_guard_mode == "post_router_live":
                from .live_guard import defaults
                breakpoints, filters = defaults(model, breakpoints, filters)
        return jobs.start(source, prompt, timeout_seconds=timeout_seconds, interactive=True, save_logits=True,
                          breakpoints=breakpoints,
                          n_predict=max_steps, ctx_size=ctx_size, gpu_layers=gpu_layers, threads=threads,
                          filters=filters if filters is not None else ["l_out", "ffn_moe_topk", "path_local_ids"], max_events=max_events,
                          max_tensor_bytes=max_tensor_bytes, max_total_bytes=max_total_bytes,
                          save_tensor_data=True, require_path_guard=True, compact_path=compact, adapters=adapter_paths(adapters),
                          route_guard_mode=route_guard_mode)

    @server.tool(annotations=read_only)
    def debug_compare_captures(reference_job_id: str, candidate_job_id: str, offset: int = 0, limit: int = 20) -> dict[str, Any]:
        """Verify matching fixed-token inputs, full logits and saved intermediate tensors. Return summary and a bounded page of tensor comparisons. Partial captures are labelled; uncaptured regions remain unverified."""
        if not 0 <= offset <= 100000 or not 1 <= limit <= 200:
            raise ValueError("offset must be 0..100000 and limit 1..200")
        result = compare_captures(jobs.trace_path(reference_job_id), jobs.trace_path(candidate_job_id))
        rows = result.pop("tensor_rows")
        result.update(tensor_rows=rows[offset:offset+limit], offset=offset, limit=limit,
                      total_tensor_rows=len(rows), has_more=offset+limit < len(rows))
        return clean(result)

    @server.tool(annotations=read_only)
    def model_tokenize(file: str, text: str) -> dict[str, Any]:
        """Load vocabulary only and return exact completion token IDs, pieces and EOS/EOT. No special-token insertion/parsing and no model-weight execution. Up to 4096 output tokens."""
        if not jobs.native: raise ValueError("Configure the native tracer for tokenization")
        return tokenize(jobs.native, model_path(file), text)

    @server.tool(annotations=read_only)
    def completion_diagnose(job_id: str) -> dict[str, Any]:
        """Score supplied correct-prefix replay: first divergent token, target rank/margin, log probability and NLL. Requires saved logits with EOS/EOT metadata. Teacher-forced scores do not demonstrate free-generation correctness."""
        return completion_diagnosis(jobs.trace_path(job_id))

    @server.tool(annotations=read_only)
    def readout_explain(reference_job_id: str, candidate_job_id: str, offset: int = 0, limit: int = 8) -> dict[str, Any]:
        """Verify a constrained readout LoRA delta against actual logits, using matching fixed-token traces with identical complete result_norm snapshots. Shows B(Ah) contributions per learned column for target/argmax tokens. Reference must have no adapter; candidate exactly one. Final-projection explanation only, not free-answer correctness or arithmetic-mechanism discovery."""
        if not 0 <= offset <= 64 or not 1 <= limit <= 16: raise ValueError("Invalid explanation page")
        result = explain_readout(jobs.trace_path(reference_job_id), jobs.trace_path(candidate_job_id))
        rows = result.pop("rows")
        result.update(rows=rows[offset:offset+limit], offset=offset, limit=limit,
                      total_rows=len(rows), has_more=offset+limit < len(rows))
        return result

    @server.tool(annotations=compute)
    def expert_gate_explain(reference_job_id: str, candidate_job_id: str, block: int,
                            focus_tokens: list[int] | None = None, offset: int = 0, limit: int = 8) -> dict[str, Any]:
        """Verify an original-ID rank-one gate adapter against recorded B phi(Ax) changes, where phi is the saved linear/relu operation. Use the same base, no reference adapter and one candidate adapter, matching fixed tokens/filters/settings, full final-block ffn_norm/ffn_moe_topk/ffn_moe_gate plus saved logits. Requires identical upstream norm and routes, <=64 rows. Reports signed/activated keys, routed/absent experts, predicted/actual deltas and focus logits. This decomposes only the gate update, not nonlinear downstream computation or answer correctness. Saves full JSON; returns <=16 rows."""
        if not 0<=offset<=64 or not 1<=limit<=16:raise ValueError("Invalid gate explanation page")
        result=explain_gate_lora(jobs.trace_path(reference_job_id),jobs.trace_path(candidate_job_id),block,focus_tokens or [])
        recording=jobs.work/(uuid.uuid4().hex+"-gate-explanation.json");result["explanation_recording_file"]=str(recording)
        with recording.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
        rows=result.pop("rows");result.update(rows=rows[offset:offset+limit],offset=offset,limit=limit,
                                             total_rows=len(rows),has_more=offset+limit<len(rows))
        return result

    @server.tool(annotations=compute)
    def lab_create(name: str) -> dict[str, Any]:
        """Create a persisted local research ledger. Add independently verified cases, freeze splits and register immutable candidates before experiments."""
        return laboratory.create(name)

    @server.tool(annotations=compute)
    def lab_add_multiplication(lab_id: str, left: int, right: int, split: str, variant: str = "standard",
                               output_contract: str = "integer", completion: str | None = None) -> dict[str, Any]:
        """Add an independent arithmetic oracle. integer keeps lexical integer grading; number accepts exact finite numeric equivalents such as 42.0. Optional completion is a validated fitting representation, not a different label. Freeze the contract before trials. Reversed operands share a group."""
        return laboratory.add_case(lab_id, multiplication_case(left, right, split, variant, output_contract, completion))

    @server.tool(annotations=compute)
    def lab_add_exact(lab_id: str, prompt: str, expected: str, split: str, group: str, verified_by: str) -> dict[str, Any]:
        """Add a human-verified exact-answer case and label provenance. This records a human assertion, not an independent automatic proof. Group paraphrases together; keep holdout semantic groups separate."""
        return laboratory.add_case(lab_id, {"id": uuid.uuid4().hex, "prompt": prompt, "expected": expected,
            "split": split, "group": group, "verifier": "exact", "oracle": {"kind": "human", "verified_by": verified_by}})

    @server.tool(annotations=compute)
    def lab_freeze(lab_id: str) -> dict[str, Any]:
        """Freeze and hash the dataset; reject overlap between holdout and training/development semantic groups. Subsequent changes require a new dataset version."""
        return laboratory.freeze(lab_id)

    @server.tool(annotations=read_only)
    def lab_info(lab_id: str, include_holdout: bool = False) -> dict[str, Any]:
        """Inspect dataset state and candidate versions. Hide held-out prompts/labels by default."""
        return laboratory.info(lab_id, include_holdout)

    @server.tool(annotations=compute)
    def lab_candidate_register(lab_id: str, name: str, file: str, adapters: list[str] | None = None) -> dict[str, Any]:
        """Register an immutable base-model/adapter composition inside model/work roots. Compact paths execute directly with mandatory guards. Relative base paths use the model root. Records source signatures, adapter hashes and inference artifact bytes."""
        path = Path(file).expanduser()
        if not path.is_absolute(): path = model_root/path
        return laboratory.register(lab_id, name, path, adapter_paths(adapters))

    @server.tool(annotations=compute)
    def lab_run(lab_id: str, candidates: list[str], mode: str = "evaluate", gpu_layers: int = 0,
                repeats: int = 1, include_holdout: bool = False, ctx_size: int = 128, n_predict: int = 8,
                paired_order_seed: int | None = None, splits: list[str] | None = None) -> dict[str, Any]:
        """Start bounded native trials and return immediately. evaluate measures free answers/cost without tracing. collect saves edit/preserve teacher-forced states. route records free-generation expert IDs and scores the actual answer, excluding holdout. paired_order_seed randomizes paired candidate order. Poll lab_status."""
        return laboratory.start(lab_id, candidates, mode, gpu_layers, repeats, include_holdout, ctx_size, n_predict, paired_order_seed, splits)

    @server.tool(annotations=compute)
    def lab_resume(lab_id: str, run_id: str, expected_native_sha256: str | None = None,
                   compress_logs: bool = False,min_free_bytes: int = 0) -> dict[str, Any]:
        """Resume a terminal cancelled/failed development evaluation without repeating validated completed model/case/repeat trials, preserving paired order, dataset and immutable candidates. Completed/holdout/live runs are refused. The native SHA256 must match; legacy runs require the frozen digest explicitly. Optional lossless Darwin log compression keeps every diagnostic byte under64 KiB allocated/4 MiB logical, and a0..1 GiB free-space guard runs before each subsequent trial. These storage settings persist for this laboratory server session. Poll lab_status."""
        if not 0<=min_free_bytes<=1024**3:raise ValueError("Use a free-space guard in0..1 GiB")
        if compress_logs:
            from .log_storage import bound_log_storage
            laboratory.completed_log_handler=lambda status:bound_log_storage(Path(status["trace_path"]).with_suffix(".log"))
        laboratory.min_free_bytes=min_free_bytes
        return laboratory.resume(lab_id,run_id,expected_native_sha256)

    @server.tool(annotations=read_only)
    def lab_status(lab_id: str, run_id: str, offset: int = 0, limit: int = 20) -> dict[str, Any]:
        """Read persisted experiment progress and a bounded page of case/trial records, including native job IDs for tensor queries and 3D replay."""
        if not 0 <= offset <= 100000 or not 1 <= limit <= 100: raise ValueError("Invalid record page")
        result = laboratory.status(lab_id, run_id); records = result.pop("records")
        result.update(records=records[offset:offset+limit], total_records=len(records), has_more=offset+limit < len(records))
        return clean(result)

    @server.tool(annotations=compute)
    def lab_cancel(run_id: str) -> dict[str, Any]:
        """Request cancellation of a background laboratory experiment; recorded artifacts remain on disk."""
        return laboratory.cancel(run_id)

    @server.tool(annotations=compute)
    def lab_fit_readout(lab_id: str, collection_id: str, margin: float = 2.0, ridge: float = 1e-6, edit_policy: str = "margin") -> dict[str, Any]:
        """Fit and persist an experimental low-rank output-weight correction from a completed collection. Uses edit/preserve only and requires preservation cases passing baseline. This is a constrained readout baseline, not ROME, causal localization, compression or proof of arithmetic generalization. Register its GGUF adapter as a new candidate and evaluate free generation/regressions."""
        return laboratory.fit(lab_id, collection_id, margin, ridge, edit_policy)

    @server.tool(annotations=compute)
    def lab_compare(lab_id: str, run_id: str, reference: str, candidate: str) -> dict[str, Any]:
        """Compare completed joint free-generation evaluations: corrections, regressions, split results and workload-matched timing pairs. Writes a report. No automatic promotion or claim of general improvement."""
        return clean(laboratory.compare(lab_id, run_id, reference, candidate))

    @server.tool(annotations=compute)
    def lab_causal_sweep(lab_id: str, candidate: str, case_id: str, block: int,
                        factors: list[float], slots: list[int | None], gpu_layers: int = 0, ctx_size: int = 128) -> dict[str, Any]:
        """Start <=16 fresh-context Qwen2MoE prefill trials including a scale-1 control. Scale the selected gate output/slot and measure margin for the first correct token. Saves before/after snapshots. This measures first-token intervention effects, not a persistent weight correction or complete-answer success. Holdout cases are excluded."""
        return laboratory.causal_start(lab_id, candidate, case_id, block, factors, slots, gpu_layers, ctx_size)

    @server.tool(annotations=compute)
    def lab_causal_decode(lab_id: str, candidate: str, case_id: str, blocks: list[int], steps: list[int],
                         factors: list[float], slots: list[int | None] | None = None, component: str = "moe_gate",
                         gpu_layers: int = 0, ctx_size: int = 128, n_predict: int = 8,
                         expert_groups: list[list[int]] | None = None,
                         channel_groups: list[list[list[int]]] | None = None,
                         all_prediction_steps: bool = False, capture_bytes: int = 16777216) -> dict[str, Any]:
        """Start complete greedy-answer interventions (0=prefill), <=4 blocks/16 tokens, two fresh controls and <=14 total factor/expert/channel combinations. channel_groups contain <=32 ordered disjoint [start,stop) output-axis intervals each. expert_groups use original live MoE IDs; groups and slots are alternatives. all_prediction_steps with steps=[] covers every computed prediction up to EOG/limit, explicitly recording unused future EOG steps. capture_bytes bounds tensor snapshots per trial (64 KiB..16 MiB); full logits and disk reserve are accounted separately. Components: moe_gate/up/down or dense ffn_out. Inspect controls_validated, schedule_completed and unreached_experts; no necessity proof from absent experts. Never forces tokens, reads holdout or persists weights. Poll lab_status."""
        return laboratory.causal_decode_start(lab_id,candidate,case_id,blocks,steps,factors,
                                              [None] if slots is None else slots,component,gpu_layers,ctx_size,n_predict,expert_groups,
                                              channel_groups,all_prediction_steps,capture_bytes)

    @server.tool(annotations=compute)
    def job_cancel(job_id: str) -> dict[str, Any]:
        """Stop an active trace. Recorded events remain on disk; the GGUF source is untouched."""
        return jobs.cancel(job_id)

    @server.tool(annotations=read_only)
    def trace_open(file: str) -> dict[str, Any]:
        """Reopen a saved .jsonl inside the work directory after a server restart; returns a handle used as job_id by trace queries. Does not resume inference."""
        return jobs.open_recording(file)

    @server.tool(annotations=read_only)
    def trace_summary(job_id: str) -> dict[str, Any]:
        """Summarize recorded nodes, layers, generated tokens and capture limits for this session's job."""
        return clean(summarize_trace(jobs.trace_path(job_id)))

    @server.tool(annotations=read_only)
    def trace_events(job_id: str, pattern: str = "", offset: int = 0, limit: int = 20,
                     kind: str = "", graph_epoch: int | None = None) -> dict[str, Any]:
        """Read a bounded page of actual JSONL events; a node filter does not imply that other nodes were unused."""
        return clean(query_trace_events(jobs.trace_path(job_id), pattern, offset, limit, kind,
                                        graph_epoch=graph_epoch))

    @server.tool(annotations=read_only)
    def moe_routing(job_id: str, file: str, offset: int = 0, limit: int = 20,
                    max_ids: int = 64) -> dict[str, Any]:
        """Map recorded routing IDs to the source expert matrices, including during a debug pause. Returns graph_epoch for each operation. Needs filters capturing ffn_moe_topk and MUL_MAT_ID nodes."""
        return clean(query_routing(jobs.trace_path(job_id), model_path(file), offset, limit, max_ids))

    @server.tool(annotations=read_only)
    def weight_recording_compare(recording_file: str, reference_file: str) -> dict[str, Any]:
        """Compare a historical weight-view recording with another GGUF on the identical saved input. Supports original-layout F32/Q3_K, <=4 rows x128 preview and64KiB total payload reads. Reports encoded differences, offsets and full-row decoded delta-weight dot input. The reference output is an estimate, not a measured kernel/logit/causal effect. No execution or weight changes; historical snapshots have no control cursor."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Comparison files must be inside configured model/work roots")
            return path
        return clean(compare_recording(recording_file, reference_file, allowed))

    @server.tool(annotations=compute)
    def model_plan_output_weights(trace_file: str, target_token_id: int,
            preserve_trace_files: list[str] | None = None, margin: float = 1.0,
            max_delta_l2: float = 10.0,
            additional_edit_trace_files: list[str] | None = None) -> dict[str, Any]:
        """Derive F32 output coefficients directly from native result_norm activations and a desired next token, with <=16 total edit/preservation contexts. additional_edit_trace_files requires the same target margin jointly on other inputs or backends; preserve_trace_files requires zero target-row change. Algebraic null-space/equality construction; no optimizer, gradients, training or model execution. Requires completed unadapted prefill-only traces, full F32 result_norm plus full logits, the same unchanged single GGUF source, width<=4096 and F32/F16 output weights. Writes a local coefficient plan, not a model. Rejects incompatible constraints and excessive norm instead of relaxing them. Shared embedding/output requires separate materialization. Predicted effects on fixed inputs are not native or full-response correctness guarantees."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Output plans require files inside configured model/work roots")
            return path
        return clean(plan_output_weights(trace_file, target_token_id, preserve_trace_files or [],
            jobs.work/(uuid.uuid4().hex+"-output-weight-plan.json"), allowed,
            margin=margin, max_delta_l2=max_delta_l2,
            additional_edit_trace_files=additional_edit_trace_files))

    @server.tool(annotations=compute)
    def model_export_output_weights(recording_file: str) -> dict[str, Any]:
        """Export a direct output-weight plan into a new standalone GGUF, without an adapter or training. Recomputes the complete plan from unchanged native traces before accepting coefficients; audits every other file byte before publication. Currently requires an existing untied F32 output.weight. Shared embedding/output and F16 projections are rejected until explicitly materialized. The original is preserved. Native token, full-answer and preservation tests are required after export."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Output export requires files inside configured model/work roots")
            return path
        return clean(export_output_weights(recording_file,
            jobs.work/(uuid.uuid4().hex+"-direct-output-weights.gguf"), allowed))

    @server.tool(annotations=compute)
    def model_plan_output_response(edit_trace_files: list[str],
            preserve_trace_files: list[str] | None = None, margin: float = 1.0,
            max_row_delta_l2: float = 10.0) -> dict[str, Any]:
        """Derive several output rows for a complete desired response, including source EOS/EOT. Supply completed native fixed-replay trajectories with full result_norm and logits: replay IDs define content tokens; the final target is EOS/EOT. All trajectories share an unchanged, untied F32 output matrix. <=16 total prediction points. Each row is constrained to zero change at other target-token steps and protected states, preventing edits from stealing one another's margins. CPU/Metal trajectories can be solved jointly. No training, optimizer, gradients, model execution or model export. Writes a local plan; fresh greedy full-response and preservation tests remain required."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Response plans require files inside configured model/work roots")
            return path
        return clean(plan_response_weights(edit_trace_files, preserve_trace_files or [],
            jobs.work/(uuid.uuid4().hex+"-output-response-plan.json"), allowed,
            margin=margin, max_row_delta_l2=max_row_delta_l2))

    @server.tool(annotations=compute)
    def model_export_output_response(recording_file: str) -> dict[str, Any]:
        """Recompute a direct multi-row response plan and export a new standalone GGUF. Only its declared untied F32 output rows may change; every other file byte is audited before atomic publication. No source overwrite, training or adapter. Complete autoregressive answers and regressions must be measured separately; fixed-prefix margins alone do not establish correctness or generalization."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Response exports require files inside configured model/work roots")
            return path
        return clean(export_response_weights(recording_file,
            jobs.work/(uuid.uuid4().hex+"-direct-output-response.gguf"), allowed))

    @server.tool(annotations=compute)
    def model_plan_scalar_weight(constraints: list[dict[str, Any]], output_channel: int,
            candidate_columns: list[int] | None = None, tolerance: float = .00001,
            max_abs_delta: float = 10.0) -> dict[str, Any]:
        """Identify a unique scalar coefficient in one recorded dense F32 matrix row. Each constraint has role edit/preserve and terms [{recording_file, coefficient}]; edits also supply desired_output. The coefficients define a caller-supplied linear aggregation of native matrix outputs, not automatically inferred attention or semantics. Uses <=16 constraints/32 total recorded terms and <=128 candidate columns (default shared visible columns). Validates full operands, unchanged source/row bytes and unedited historical snapshots. Rejects ambiguity, conflicts, no-op and excessive deltas. No gradients, optimizer, training, donor model or execution. Writes a local plan; actual downstream and full-response effects need native testing."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Scalar plans require files inside configured model/work roots")
            return path
        return clean(plan_scalar_weight(constraints, output_channel, candidate_columns,
            jobs.work/(uuid.uuid4().hex+"-scalar-weight-plan.json"), allowed,
            tolerance=tolerance, max_abs_delta=max_abs_delta))

    @server.tool(annotations=read_only)
    def trace_locate_divergence(reference_trace_file: str, candidate_trace_file: str,
            tolerance: float = .000001, max_rows: int = 4) -> dict[str, Any]:
        """Locate the first different complete captured activation in matched fixed-input native traces. Requires a healthy/reference activation trace; reads no reference weight payload, executes no model and changes no files. Reports first divergence only within selected captured checkpoints, not the original root cause. For a dense F32 MUL_MAT with its complete identical input captured earlier, proposes changed output rows and bounded reference/candidate token-row outputs for scalar repair. Preserves operation/order identity so a RESHAPE alias cannot replace the actual matrix node. Requires complete finite supported captures, unchanged single sources and matched tokenizer/runtime; <=8MiB JSONL,16MiB activation sidecar per trace,4MiB/tensor,4096events. Semantic correctness and general layer localization without reference activations are not established."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Localization requires files inside configured model/work roots")
            return path
        return clean(locate_divergence(reference_trace_file, candidate_trace_file, allowed,
                                      tolerance=tolerance, max_rows=max_rows))

    @server.tool(annotations=compute)
    def model_plan_affine_response(cases: list[dict[str, Any]], candidate_columns: list[int] | None = None,
            score_gap: float = .25, max_abs_delta: float = 10.0) -> dict[str, Any]:
        """Derive a feasible internal V-weight interval from only the broken model, native activations and desired tokens. cases=[{trace_file,target_token_ids}]; omit targets to use fixed replay IDs plus EOS/EOT. No healthy/reference model or activations. STRICT sparse dense-Llama family: F32<=64MiB, width<=512,vocab<=1024,layers<=8, equal Q/KV head counts, zero Q/K, zero FFNs and zero later attention branches, <=16 active first-O columns. These conditions are verified from source weights. Captures require attn_norm-0,kq_soft_max-0,last l_out,result_norm and full logits on fixed prefixes. <=8 traces/16 prediction points. Reads source readout weights, cancels the common positive final RMS factor and intersects argmax inequalities for one first-V entry. Selects the F32 midpoint of the unique feasible ENTRY's real-arithmetic interval; value is not globally unique. FP32/F16 runtime rounding is NOT certified over the interval: fresh native free-response validation is mandatory. No optimizer, gradients, training or execution; writes a bounded local plan."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Affine plans require files inside configured model/work roots")
            return path
        return clean(plan_affine_response(cases, jobs.work/(uuid.uuid4().hex+"-affine-response-plan.json"), allowed,
            candidate_columns=candidate_columns, score_gap=score_gap, max_abs_delta=max_abs_delta))

    @server.tool(annotations=compute)
    def model_export_affine_response(recording_file: str) -> dict[str, Any]:
        """Recompute a source-only affine-response plan, verify its structural certificate and original native snapshots, then publish a new GGUF with one F32 first-V entry replaced. Every other file byte is audited before publication. Source unchanged, no healthy/reference weights or activations, no adapter or training. Nominal interval feasibility does not certify native rounding, complete answers or generalization; run fresh inference."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Affine exports require files inside configured model/work roots")
            return path
        return clean(export_affine_response(recording_file,
            jobs.work/(uuid.uuid4().hex+"-source-only-repaired.gguf"), allowed))

    @server.tool(annotations=read_only)
    def activation_solve_metric_response(vectors: list[list[float]], responses: list[float],
            calibration_vectors: list[list[float]], strength: float = 1000.) -> dict[str, Any]:
        """Solve activation equalities A*s=b while minimizing a declared calibration-response quadratic metric, by direct Cholesky/equality algebra. Optional NumPy required;1..64 equality rows,1..16 nonzero calibration rows, width1..128, finite values abs<=1e6, responses0..1e6, strength0..1000. Calibration rows are normalized individually; G=I+strength*mean(unit(c).T*unit(c)). Returns solution and objective/residual diagnostics. Same equality rank/compatibility/residual gates as the existing solver. No gradient, iterative optimizer, training, native execution, file writes or weight export. Soft calibration is not a semantic/global preservation guarantee; caller must bind source activations and verify serialized coefficients/native behavior separately."""
        solution, geometry = solve_metric_response(vectors, responses, calibration_vectors, strength)
        return clean({'solution': solution, 'geometry': geometry})

    @server.tool(annotations=read_only)
    def python_evaluate_cases(prefix: str, completion: str, function_name: str,
            arguments: list[str], examples: list[dict[str, Any]]) -> dict[str, Any]:
        """Evaluate declared examples of an extracted single-return Python function via a bounded pure AST interpreter, never exec/eval or generated calls/imports/attributes. <=16KiB combined text,256 AST nodes,24 nesting levels,1..8 arguments,1..64 bounded scalar/sequence examples. Supports bounded int/bool/string arithmetic and lists/tuples, bool short circuit, chained comparisons, conditional expressions, bounded sequence slices and explicitly interpreted abs/min/max/sorted/len. Returns pass, logic_failure, invalid_python or unsupported separately. Unsupported syntax/budget cases are NOT confirmed model logic errors. Only the first function before a nonempty top-level line is examined; complete output formatting, arbitrary Python and general competence are not certified. No model execution, weight changes, training or external files."""
        return clean(evaluate_python_cases(prefix, completion, function_name, arguments, examples))

    @server.tool(annotations=read_only)
    def python_compare_cases(prefix: str, before_completion: str, after_completion: str, function_name: str,
            arguments: list[str], examples: list[dict[str, Any]]) -> dict[str, Any]:
        """Compare two extracted single-return Python completions on identical declared examples using the bounded pure AST interpreter. Reports each regression, improvement, preserved pass, still-failing or unknown pair, even if aggregate function scores tie. Unsupported inputs remain unknown and block the declared-example gate. Invalid supplied Python is an operational failure, without claims about a longer generation budget. Same evaluator bounds: <=16KiB prefix+each completion,256 AST nodes,1..64 examples. No exec/eval, arbitrary generated calls, model execution, weight edits, training or global model-promotion claim."""
        return clean(compare_python_cases(prefix, before_completion, after_completion, function_name, arguments, examples))

    @server.tool(annotations=compute)
    def python_evaluate_trace_cases(trace_file: str, prefix: str, function_name: str,
            arguments: list[str], examples: list[dict[str, Any]], reference_next_token_id: int | None = None) -> dict[str, Any]:
        """Evaluate a complete recorded greedy Python continuation, bound to its actual GGUF and supplied partial function prefix. Passive noninteractive single-model free generation1..64tokens, no replay/adapters/edits; trace<=8MiB,<=4096events, full finite logits<=64MiB, model<=4GiB/vocab<=262144. Explicit SPM or standard GPT2/Qwen2 byte-BPE token/type arrays required. Decode prompt and generated token bytes from GGUF, verify provided prefix is the actual prompt suffix, all chosen logits/greedy IDs/positions/EOG and termination. Runs the existing bounded pure AST evaluator, never exec/eval/inference. Writes a new evidence receipt after fresh source/trace/logits SHA/stat/root/alias guards. Prefix+completion<=16KiB, inputs<=64KiB,1..64examples with existing bounded types. Optional reference-next-token match is SEPARATE from full function test results. Unsupported remains unknown; invalid source is a failure within recorded budget. A passing extracted function does not certify output formatting, general competence or a safe weight edit. Saved-record consistency is not native runtime attestation or source arithmetic; tensor payloads are not read. No native process or weight changes. Existing string-based Python tools unchanged."""
        def allowed(file):
            path=Path(file).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work,model_root)):
                raise ValueError('Function evidence requires files inside configured model/work roots')
            return path
        return clean(evaluate_trace_cases(trace_file,prefix,function_name,arguments,examples,allowed,
            reference_next_token_id=reference_next_token_id,output=jobs.work/(uuid.uuid4().hex+'-python-function-evidence.json')))

    @server.tool(annotations=read_only)
    def trace_compare_last_ffn_numerics(trace_file: str, readout_rows: list[int] | None = None,
            full_readout: bool = False, engine: str = "python") -> dict[str, Any]:
        """Read-only reconstruction of actual dense Llama/Qwen2 last FFN with typed F16/F32 down/readout coefficients and F32 native inputs. Requires complete passive fixed-prefix ffn_swiglu/ffn_out/ffn_inp/l_out/result_norm/logit captures with graph links. <=16 points, width<=4096, FFN<=8192. Detects tied embedding readout, excludes final biases/scales. Default checks union of top8 native-logit rows per point; omitted vocabulary is NOT certified. Explicit full_readout requires optional NumPy acceleration for large matrices. engine=python uses stdlib fsum with16M product bound; engine=numpy widens serialized coefficients to float64 in<=64KiB read blocks. Returns nominal versus native errors, no kernel-order theorem, weight changes, training or model execution."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Numeric comparisons require files inside configured model/work roots")
            return path
        return clean(compare_last_ffn_numerics(trace_file, allowed, readout_rows=readout_rows,
            full_readout=full_readout, engine=engine))

    @server.tool(annotations=compute)
    def model_plan_half_ffn_response(cases: list[dict[str, Any]], column_count: int = 128,
            score_gap: float = 1., max_delta_l2: float = 100.) -> dict[str, Any]:
        """Derive a sparse-column F16 last-FFN response plan from source-only passive fixed-replay snapshots. Requires optional NumPy numerics dependency. cases=[{trace_file,role:edit|preserve,target_token_ids}], explicit desired IDs for edits including the final recorded target; prior IDs must match forced replay. Preserve IDs optional; when given, verify every source argmax. Dense Llama/Qwen2, source<=4GiB, final width<=4096, hidden<=8192, F16 down<=16MiB, F16/F32 bias-free readout<=512MiB, F32 final RMS. <=12 traces/64 points/32 edit points/12 distinct targets/16M source logits, <=16 points per trace. Choose1..128 highest-energy hidden columns and solve joint equalities; verify actual stored-half nominal target gaps and protected full-vocabulary logits<=.001. Writes complete provenance, factors and planned candidate SHA. No training, optimizer, healthy reference, model execution or source edits. Finite-prefix nominal checks do not certify native rounding, free answers or generalization."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("F16 plans require files inside configured model/work roots")
            return path
        return clean(plan_half_ffn(cases, jobs.work/(uuid.uuid4().hex+"-half-ffn-plan.json"), allowed,
            column_count=column_count, score_gap=score_gap, max_delta_l2=max_delta_l2))

    @server.tool(annotations=compute)
    def model_export_half_ffn_response(recording_file: str) -> dict[str, Any]:
        """Recompute a sparse F16 response plan from original source and all hashed snapshots, then atomically publish a new GGUF changing only declared final-FFN columns. Refuse modified plans/stale sources/changed sidecars. Audit every unowned byte and whole-candidate SHA before publication. Source unchanged, no adapter/training/native execution. Fresh native replay and free functional evaluation remain mandatory."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("F16 exports require files inside configured model/work roots")
            return path
        return clean(export_half_ffn(recording_file,
            jobs.work/(uuid.uuid4().hex+"-half-ffn-response.gguf"), allowed))

    @server.tool(annotations=compute)
    def model_plan_float_ffn_response(cases: list[dict[str, Any]], calibration_trace_files: list[str] | None = None,
            columns: list[int] | None = None, calibration_strength: float = 1000.,
            score_gap: float = 1., max_delta_l2: float = 100., max_trace_count: int = 16, max_columns: int = 128, direction_mode: str = "target",
            max_hard_points: int = 96, max_source_logits: int = 16_000_000, retained_responses: dict[str, float] | None = None) -> dict[str, Any]:
        """Derive a source-bound F32 last-FFN plan from dense Llama/Qwen2 F16/F32 fixed-prefix traces, optional NumPy required. cases={trace_file,role:edit|preserve,target_token_ids,frame_roles}. Edit IDs include every prediction, preceding IDs must match replay. Per-frame edit/preserve/auto; omitted edit roles default auto, preserving all source logits where argmax already matches desired. Explicit preserve must match source argmax. Optional<=16 prefill-only calibration traces define a soft metric, not semantic preservation. <=16 hard traces by default, explicit max_trace_count=18,20,21 or24 permits that many. Default96 hard points and16M total source logits; separate explicit max_hard_points=128 and max_source_logits=20000000 or24000000 permit full longer sets. Still<=48 edits/16 target types,<=16 points per trace. Source<=4GiB, F16 down<=16MiB or F32 down<=32MiB, outputF32, width<=4096, hidden<=8192, F16/F32 bias-free head<=512MiB, F32 RMS;<=4096 tensors. columns=1..128 sorted indices by default; explicit max_columns=512 permits up to512 (also the automatic highest-energy count). Calibration rows are normalized in the selected subspace, so changing columns changes their metric. direction_mode=target(default), or explicit target_minus_source uses desired minus actual-source readout rows (one source argmax per target); intersects full-vocabulary scalar bounds and requires a positive interior cushion, refuses infeasible intervals without fallback. Optional retained_responses maps canonical token-ID strings to exact previous positive scalars for target_minus_source factors; each must stay strictly within its freshly recomputed full-vocabulary interval and satisfy every inequality, otherwise refuse. Other factors use the original interior selection rule. Verify full source vocabulary, actual stored-F32 target gaps and protected logits<=.001. Hash complete virtual candidate without model export. No training, gradient, optimizer, healthy reference, native execution or source change. Finite recorded numerical gates do not certify full answers, generalization or efficiency."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("F32 plans require files inside configured model/work roots")
            return path
        return clean(plan_float_ffn(cases, jobs.work/(uuid.uuid4().hex+"-float-ffn-plan.json"), allowed,
            calibration_trace_files=calibration_trace_files, columns=columns,
            calibration_strength=calibration_strength, score_gap=score_gap, max_delta_l2=max_delta_l2,
            max_trace_count=max_trace_count,max_columns=max_columns,direction_mode=direction_mode,
            max_hard_points=max_hard_points,max_source_logits=max_source_logits,retained_responses=retained_responses))

    @server.tool(annotations=compute)
    def model_export_float_ffn_response(recording_file: str) -> dict[str, Any]:
        """Recompute an entire source-bound F32 receipt from current source and all fixed/calibration snapshots. Reject modified coefficients, graph, roles, source or sidecars. Store only the last down tensor inF32 and edit declared columns; audit metadata and every other raw tensor payload, while directory offsets/storage size change. Verify planned whole-candidate SHA and all receipt/source/sidecar bindings BEFORE atomic no-clobber publication. No source edit, training, adapter or native execution. Fresh CPU/Metal replay/free functional/regression checks remain required; export does not certify complete answers or generally better model."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("F32 exports require files inside configured model/work roots")
            return path
        return clean(export_float_ffn(recording_file, jobs.work/(uuid.uuid4().hex+"-float-ffn-response.gguf"), allowed))

    @server.tool(annotations=compute)
    def model_export_compiled_ffn_response(recording_file: str, reuse_verified_receipt: bool = True) -> dict[str, Any]:
        """Export an EXISTING compiled free-direction v97 or restricted-scale v98 recipe to a new standalone GGUF. Verify exact legacy parent, source full-vocabulary/KKT/spectral certificate, stored-F32 gates and whole-candidate SHA through the same bounded proof cache used for inspection; false forces fresh parent and compiled verification. Rehash ALL source/receipt/parent/plan/snapshot dependencies and aliases with current root policy before atomic no-clobber publication. Copy only verified factors, no new fitting or alternative weights. Audit metadata and all other tensor payloads; source preserved. New output is deterministic for the receipt. No native execution or new quality/preservation/generalization claim: fresh replay, complete answers and regressions remain separate. Legacy receipts use model_export_float_ffn_response."""
        def allowed(file):
            path=Path(file).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work,model_root)):
                raise ValueError('Compiled exports require files inside configured model/work roots')
            return path
        return clean(export_compiled_ffn(recording_file,
            jobs.work/(uuid.uuid4().hex+'-compiled-ffn-response.gguf'),allowed,
            reuse_verified_receipt=reuse_verified_receipt))

    @server.tool(annotations=compute)
    def model_explain_ffn_response_identifiability(recording_file: str, query_trace_file: str | None = None,
            frame_index: int = 0, target_token_id: int | None = None, relative_slack: float = .05,
            top_k: int = 16, weight_row: int | None = None, token_a: int | None = None, token_b: int | None = None, reuse_verified_receipt: bool = True, include_factor_contributions: bool = False) -> dict[str, Any]:
        """Verify an existing source-bound F32 response receipt and explain one unrounded factor's numerical identifiability. Legacy receipts recompute exactly on cache miss. Compiled free-direction v97 and restricted-scaling v98 receipts instead reverify their exact legacy parent, source-centered whole-readout metric, EVERY desired-versus-rival margin, primal/dual/KKT and source-only stored-F32 candidate SHA; producer passed audits/covariance archives and candidate files are never trusted/read. Compiled proof uses width<=1024,vocab<=262144,head<=512MiB,1..16factors/48edit states/128active inequalities. Reports distinguish exact legacy recomputation from compiled_certificate_verified; hypothetical U intervals do not reverify the compiled joint optimum or F32 alternatives. Default reuse_verified_receipt=True reuses only a bounded private proof/fit vectors after fresh ALL dependency SHA/stat/root/resolution checks. Compiled verification may reuse an already exact-verified parent with the same verifier/vector-collector identities; compiled-first calls also cache a freshly recomputed parent using only its own source/recording dependencies. False bypasses both caches. Missing/evicted proof falls back to full verification; stale dependencies reject rather than silently fall back. Cache8 entries/8MiB payload, no query conclusions cached; false forces full verification. Fresh query arithmetic and final atomic input checks always. Report cache hit versus recomputed_this_call; rank/nullity/conditioning, minimum calibration-metric objective and individual coefficient bounds under relative_slack0..1. Optional same-source passive fixed query/frame0..15: source graph/full selected vocabulary verified; query-response and optional token_b-minus-token_a pre-RMS gap intervals. Other factors fixed. Optional include_factor_contributions=True (requires query and token pair) adds source pre-RMS gap and every factor response, pair slope, signed unrounded contribution and conserved total. False(default) preserves existing report shape. No additional inference, model write or source arithmetic pass; this is not stored-F32 rounding, final-RMS decomposition or an independent factor intervention. Optional weight_row shows source values/byte offsets/plannedF32 point and unrounded individual intervals; endpoints are not joint edits. NumPy required; receipt<=4MiB,source<=4GiB,default96 hard/16 calibration rows with existing receipt explicit128 hard and20M/24M source-logit budgets supported,1..512 declared coordinates,top1..64. Query sidecars<=1MiB captures/16MiB logits; all finite graph frames checked, arithmetic gate selected-frame only. SVD rank threshold1e-12 and original equality residual<=1e-6; bounds for retained-rank linear model, not exhaustive tolerance-feasible/rounded models. Atomic new JSON with full input SHA/stat recheck. No new weight plan, model write, inference, training, native/whole-answer correctness claim or query fitting."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Identifiability requires files inside configured model/work roots")
            return path
        return clean(explain_ffn_identifiability(recording_file, allowed, query_trace_file=query_trace_file,
            frame_index=frame_index, target_token_id=target_token_id, relative_slack=relative_slack,
            top_k=top_k, weight_row=weight_row, token_a=token_a, token_b=token_b,reuse_verified_receipt=reuse_verified_receipt,include_factor_contributions=include_factor_contributions,
            output=jobs.work/(uuid.uuid4().hex+"-ffn-identifiability.json")))

    @server.tool(annotations=compute)
    def model_compare_ffn_responses(before_recording_file: str, after_recording_file: str,
            query_trace_file: str, target_token_id: int, token_a: int, token_b: int,
            frame_index: int = 0, reuse_verified_receipt: bool = True) -> dict[str, Any]:
        """Compare two existing verified F32 response recipes at the SAME source query/frame0..15 and token_b-minus-token_a pair. Select a target factor present in both receipts. Legacy exact or compiled source/KKT/F32 proof and bounded private proof cache run separately for both; compiled formats v97/v98 are supported. For compiled comparisons both_receipts_verified=True is distinct from both_receipts_exactly_verified, verification kinds and direction L2 norms are explicit; unchanged fitted boosts do not imply unchanged direction amplitudes. fresh query arithmetic is never cached. Report source gap, before/after response, pair slope, signed contribution/change, fitted-boost/direction/source-token equality, added/removed factors and conserved unrounded total. Same source file/SHA and tensor geometry required; declared coordinate sets may differ. Both proofs, original aliases and all source/query/receipt dependencies rechecked through atomic publication, including after the second analysis. Default identifiability reports remain unchanged. No native execution, model/weight write, training, candidate tensor reads or evaluation fitting. Unrounded recipe comparison only: not stored-F32 rounding, independent factor intervention, final RMS, native argmax or whole-answer correctness. Use model_explain_ffn_logit_change for physical stored-weight effects. Existing limits apply separately to each receipt (4MiB,512columns,explicit128hard/24Msource logits supported); new JSON<=256KiB."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Response comparison requires files inside configured model/work roots")
            return path
        return clean(compare_ffn_responses(before_recording_file,after_recording_file,query_trace_file,
            frame_index,target_token_id,token_a,token_b,allowed,reuse_verified_receipt=reuse_verified_receipt,
            output=jobs.work/(uuid.uuid4().hex+"-ffn-response-comparison.json")))

    @server.tool(annotations=compute)
    def model_explain_ffn_logit_change(before_trace_file: str, after_trace_file: str,
            frame_index: int, token_a: int, token_b: int, top_k: int = 24) -> dict[str, Any]:
        """Explain one token_b-minus-token_a gap change from actual stored last-FFN weights and native activations. Passive fixed-prefix Llama/Qwen2 F16/F32 traces, identical tokenizer/prompt/replay, incoming activation/residual and every non-down payload/metadata. Stream ALL last-down cells, report bounded top1..64 signed contributors with weights, activations and byte offsets; preserve positive/negative/unlisted sums. Verify selected native state and FULL vocabulary <=.001; separate final RMS scale from linear pre-RMS attribution. <=16 frames per recording; choose one frame0..15. Source<=4GiB, down<=16MiB F16/32MiB F32, width<=4096, hidden<=8192, F16/F32 head<=512MiB; optional NumPy. Bind whole sources and every snapshot, recheck before atomic new JSON receipt. No solve/edit/training/native execution; top cells are not independently safe edits or proof of whole-answer correctness/cause."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("FFN contrast requires files inside configured model/work roots")
            return path
        return clean(explain_ffn_change(before_trace_file, after_trace_file, frame_index, token_a, token_b,
            allowed, top_k=top_k, output=jobs.work/(uuid.uuid4().hex+"-ffn-contrast.json")))

    @server.tool(annotations=compute)
    def model_compare_ffn_matrices(before_model_file: str, after_model_file: str,
            query_trace_file: str, frame_index: int, token_a: int, token_b: int,
            top_k: int = 24, reuse_verified_models: bool = True) -> dict[str, Any]:
        """Compare ACTUAL stored last-down weights of two GGUFs using ONE completed passive fixed-prefix recording. Its reference model may be a third GGUF. Verify identical dense Llama/Qwen2 geometry, metadata and EVERY non-down payload for all models; source graph/down and selected full vocabulary must reproduce within.001. F16/F32 weights only; source<=4GiB, down<=16/32MiB, width<=4096, hidden<=8192, head<=512MiB, query<=8MiB with<=1MiB data/16MiB logits and1..16frames. Report signed token_b-minus-token_a contributions grouped by input FFN neuron, bounded top1..64 columns and each column's strongest stored cell/byte offsets, positive/negative/unlisted sums and conserved total. Separate weight effect at before RMS scale from joint RMS rescaling. Before/after full-vocabulary argmaxes are PREDICTIONS at the supplied input; they are NOT verified native/free outputs and can be counterfactual after greedy divergence. Model-only private proof/raw-byte cache4entries/96MiB, fresh whole-file SHA/stat/root/alias checks EVERY call; false forces cold proof. Queries/results never cached. Atomic new JSON report, no weight plan/edit/model write/inference/training or independently safe neuron deletion/intervention. Existing two-native-trace model_explain_ffn_logit_change remains available for measured effects."""
        def allowed(file):
            path=Path(file).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work,model_root)):
                raise ValueError('Matrix attribution requires files inside configured model/work roots')
            return path
        return clean(compare_ffn_matrices(before_model_file,after_model_file,query_trace_file,
            frame_index,token_a,token_b,allowed,top_k=top_k,reuse_verified_models=reuse_verified_models,
            output=jobs.work/(uuid.uuid4().hex+'-ffn-matrix-attribution.json')))

    @server.tool(annotations=compute)
    def model_explain_swiglu_change(before_trace_file: str, after_trace_file: str,
            frame_index: int, token_a: int, token_b: int, top_k: int = 24) -> dict[str, Any]:
        """Explain measured token_b-minus-token_a change when last-FFN GATE/UP/DOWN differ. Two completed passive fixed-prefix native Llama/Qwen2 traces, same prompt/replay/tokenizer and byte-identical incoming normalized input/residual. Require ffn_norm, ffn_gate, ffn_up, ffn_swiglu, ffn_out, ffn_inp, l_out and result_norm captures; validate graph dependencies, actual stored F16/F32 gate/up/SwiGLU/down and BOTH FULL vocabularies within .001. Every other tensor payload and metadata must match. Separate down-weight change at before activation, measured activation change at after down (includes native rounding), and joint final RMS rescaling; signed top1..64 neurons with input/output coefficient values and byte offsets conserve nominal gap including unlisted neurons. <=4GiB/model, width<=4096, hidden<=8192, gate/up/down<=16MiB F16 or32MiB F32, query<=8MiB/1MiB data/16MiB logits,1..16frames. Optional numerics; no query/model cache. Fresh SHA/stat/root/alias checks and atomic new JSON report. No inference, training, model edit, weight plan, individual neuron ablation or whole-answer proof. Existing down-only tools keep their strict contracts."""
        def allowed(file):
            path=Path(file).expanduser()
            if not path.is_absolute():path=jobs.work/path
            path=path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work,model_root)):
                raise ValueError('SwiGLU attribution requires configured model/work roots')
            return path
        return clean(explain_swiglu_change(before_trace_file,after_trace_file,frame_index,
            token_a,token_b,allowed,top_k=top_k,
            output=jobs.work/(uuid.uuid4().hex+'-swiglu-attribution.json')))

    @server.tool(annotations=compute)
    def model_plan_last_ffn_response(edit_trace_files: list[str], preserve_trace_files: list[str] | None = None,
            score_gap: float = 1., max_delta_l2: float = 100.) -> dict[str, Any]:
        """Derive internal last-FFN weights algebraically from desired replay tokens plus EOS, using only the source's native activations/readout. No training, optimizer, gradients or healthy reference. Supports canonical untied F32 dense Llama <=64MiB, width<=512, FFN<=2048, vocab<=1024, layers<=8. Earlier nonlinear attention/FFNs need not be zero. Requires actual last-layer ffn_swiglu, ffn_out, ffn_inp, l_out and result_norm captures with verified graph links and full logits. <=8 traces, <=16 edit points and <=64 total prediction points (<=16 per trace). Readout directions and joint hidden-state equality solves define a bounded low-rank down-projection delta. score_gap is BEFORE common final RMS scaling. Preservation applies only to captured prefixes. Writes a plan; nominal algebra does not certify native rounding, complete responses or unseen prompts."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Last-FFN plans require files inside configured model/work roots")
            return path
        return clean(plan_last_ffn(edit_trace_files, preserve_trace_files or [],
            jobs.work/(uuid.uuid4().hex+"-last-ffn-plan.json"), allowed,
            score_gap=score_gap, max_delta_l2=max_delta_l2))

    @server.tool(annotations=compute)
    def model_export_last_ffn_response(recording_file: str) -> dict[str, Any]:
        """Recompute the complete last-FFN response plan, then publish a standalone GGUF with only its final dense down-projection replaced. Audits every file byte outside that matrix. Source unchanged, no adapter or training. Fresh native fixed-replay, free-response and preservation tests remain mandatory."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Last-FFN exports require files inside configured model/work roots")
            return path
        return clean(export_last_ffn(recording_file,
            jobs.work/(uuid.uuid4().hex+"-last-ffn-response.gguf"), allowed))

    @server.tool(annotations=compute)
    def model_export_scalar_weight(recording_file: str) -> dict[str, Any]:
        """Recompute a direct scalar plan from recorded operands and publish a new GGUF with exactly one dense F32 coefficient replaced. Audit every other file byte before atomic publication; original remains unchanged. No adapter, training or donor weights. Native operator, full-response and preservation tests remain separate requirements."""
        def allowed(file):
            path = Path(file).expanduser()
            if not path.is_absolute(): path = jobs.work/path
            path = path.resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(root) for root in (jobs.work, model_root)):
                raise ValueError("Scalar exports require files inside configured model/work roots")
            return path
        return clean(export_scalar_weight(recording_file,
            jobs.work/(uuid.uuid4().hex+"-scalar-repaired.gguf"), allowed))

    @server.tool(annotations=read_only)
    def routing_summary(job_id: str, layers: list[int] | None = None, offset: int = 0, limit: int = 20,
                        sort: str = "position", margin_thresholds: list[float] | None = None) -> dict[str, Any]:
        """Router margins for every recorded row: selected original experts and weights, logit_margin (weakest selected minus best unselected logit), runner-up, order gap, entropy, selected probability mass, and whether IDs/weights agree with the scores. Record ffn_moe_logits or ffn_moe_probs plus ffn_moe_topk/ffn_moe_weights with save_tensor_data. sort="margin" lists the most fragile rows first. Describes the observed run only: validate each capture configuration against a no_trace control before reading margins as properties of the unobserved model."""
        return clean(summarize_routing(jobs.trace_path(job_id), layers, offset, limit, sort, margin_thresholds))

    @server.tool(annotations=read_only)
    def routing_compare(job_id: str, other_job_id: str, layers: list[int] | None = None, offset: int = 0,
                        limit: int = 20, margin_thresholds: list[float] | None = None) -> dict[str, Any]:
        """Align two traces (backends, base vs edited model, observed vs other runs) on the same blocks, batches and token positions; rows at or after the first differing input token are excluded. Counts identical routes, order-only changes and expert-set changes, bins set changes by the first trace's logit_margin and reports router-logit drift. Routing preservation of an edit is a measurement on the quantized model actually used, not a consequence of its formula."""
        return clean(compare_routing(jobs.trace_path(job_id), jobs.trace_path(other_job_id), layers, offset, limit,
                                     margin_thresholds))

    @server.tool(annotations=read_only)
    def routing_coverage(job_ids: list[str], layers: list[int] | None = None, permutations: int = 16, seed: int = 0,
                         top_experts: int = 8, expert_count: int | None = None) -> dict[str, Any]:
        """Distinct (block, expert) slots selected across 1..512 traces, the union's growth as traces are added (given order and seeded random orders), the slots added by the last tenth of traces, and per-block selection counts, weight mass and unused experts. Use new, non-final prompts: a curve still rising at the end has not saturated, and an unselected expert is not proven unnecessary."""
        if not isinstance(job_ids, list) or not 1 <= len(job_ids) <= 512:
            raise ValueError("Provide 1..512 trace handles")
        return clean(cover_routing([jobs.trace_path(job) for job in job_ids], layers, permutations, seed, top_experts,
                                   expert_count))

    @server.tool(annotations=read_only)
    def capture_budget(file: str, sites: list[str], tokens: int, n_kv: int | None = None,
                       blocks: list[int] | None = None, dtype: str = "f32", max_tensor_bytes: int = 65536,
                       max_total_bytes: int = 16777216) -> dict[str, Any]:
        """Estimate capture bytes per site from the GGUF's own dimensions before recording: per token and block, per event (one submitted batch of `tokens` rows) and in total over the chosen blocks. Flags events that would exceed max_tensor_bytes (saved as partial prefixes) and totals above max_total_bytes. Attention (kq, kq_soft_max) grows with n_kv, which includes cache padding. dtype f32 matches the current tracer; f16 plans a streaming mode. Reads metadata only."""
        return clean(estimate_capture_budget(model_path(file), sites, tokens, n_kv, blocks, dtype, max_tensor_bytes,
                                             max_total_bytes))

    @server.tool(annotations=read_only)
    def activation_read(job_id: str, trace_index: int, start: int = 0, count: int = 16) -> dict[str, Any]:
        """Read exact values from a persisted activation prefix; requires save_tensor_data on trace_start."""
        return clean(read_activation(jobs.trace_path(job_id), trace_index, start, count))

    try:
        server.run(transport="stdio")
    finally:
        laboratory.close()
        jobs.close()
        for preview in previews:
            preview.shutdown()
            preview.server_close()
