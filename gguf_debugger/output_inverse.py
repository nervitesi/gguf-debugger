"""Direct, constrained algebraic output-weight plans from native activations.

No optimizer, gradients, adapters or training loop. A plan is conditional on
fixed recorded final activations; export and native response validation are
separate gates. Preservation is finite-context, never a general guarantee.
"""
import hashlib
import math
from pathlib import Path
import json
import struct
import shutil
import os

from .editing import _hidden_states
from .logits import _read_index, _read_row
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events
from .rewrite import _output_model


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def solve_direction(activation, controls, boost):
    """Project the desired activation outside the protected span, twice."""
    a = list(map(float, activation))
    controls = [list(map(float, row)) for row in controls]
    if (not 1 <= len(a) <= 4096 or len(controls) > 15 or
            any(len(row) != len(a) for row in controls) or
            not all(math.isfinite(x) for row in [a, *controls] for x in row) or
            not math.isfinite(boost) or boost < 0 or boost > 1e6):
        raise ValueError('Invalid bounded activation constraints')
    if boost == 0:
        return [0.]*len(a), {'protected_rank': 0, 'relative_available_direction': None}
    norm = math.sqrt(dot(a, a))
    if norm < 1e-12:
        raise ValueError('Zero activation cannot control output weights')
    basis = []
    for row in controls:
        original = math.sqrt(dot(row, row))
        if original < 1e-12:
            continue
        v = [x/original for x in row]
        for _ in range(2):
            for q in basis:
                coefficient = dot(v, q)
                v = [x-coefficient*y for x, y in zip(v, q)]
        length = math.sqrt(dot(v, v))
        if length > 1e-10:
            basis.append([x/length for x in v])
    direction = [x/norm for x in a]
    for _ in range(2):
        for q in basis:
            coefficient = dot(direction, q)
            direction = [x-coefficient*y for x, y in zip(direction, q)]
    relative = math.sqrt(dot(direction, direction))
    if relative < 1e-6:
        raise ValueError('Incompatible or ill-conditioned constraints: target lies in protected span')
    response = dot(direction, a)
    delta = [x*boost/response for x in direction]
    if not all(math.isfinite(x) for x in delta):
        raise ValueError('Nonfinite algebraic solution')
    return delta, {'protected_rank': len(basis), 'relative_available_direction': relative}


def solve_equalities(vectors, responses, *, max_constraints=16):
    """Solve fixed-activation equalities; callers may opt into a bound <=96 or explicit128.

    The default stays16. Rank, compatibility and residual thresholds are
    unchanged when a caller needs more protected trajectory states.
    """
    if type(max_constraints) is not int or not (1 <= max_constraints <= 96 or max_constraints == 128):
        raise ValueError('Joint equality capacity must be an integer1..96 or explicit128')
    if not vectors or len(vectors) != len(responses) or len(vectors) > max_constraints:
        raise ValueError(f'Expected 1..{max_constraints} joint equality constraints')
    width = len(vectors[0])
    if (not 1 <= width <= 4096 or any(len(v) != width for v in vectors) or
            not all(math.isfinite(x) for v in vectors for x in v) or
            not all(math.isfinite(x) and 0 <= x <= 1e6 for x in responses)):
        raise ValueError('Invalid finite joint constraints')
    basis, projections = [], []
    for vector, response in zip(vectors, responses):
        norm = math.sqrt(dot(vector, vector))
        if norm < 1e-12:
            if response != 0:
                raise ValueError('Zero activation cannot produce nonzero response')
            continue
        v, value = [x/norm for x in vector], response/norm
        for _ in range(2):
            for q, projection in zip(basis, projections):
                coefficient = dot(v, q)
                v = [x-coefficient*y for x, y in zip(v, q)]
                value -= coefficient*projection
        remaining = math.sqrt(dot(v, v))
        if remaining < 1e-6:
            if abs(value) > 1e-10:
                raise ValueError('Incompatible or ill-conditioned joint constraints')
            continue
        basis.append([x/remaining for x in v])
        projections.append(value/remaining)
    delta = [math.fsum(q[j]*p for q, p in zip(basis, projections)) for j in range(width)]
    if any(abs(dot(v, delta)-b) > 1e-6 for v, b in zip(vectors, responses)):
        raise ValueError('Joint algebraic residual exceeds bound')
    return delta, {'joint_rank': len(basis), 'joint_constraint_count': len(vectors)}


def _snapshot(file, allowed, frame_index=None):
    if frame_index is not None and (type(frame_index) is not int or not 0 <= frame_index < 16):
        raise ValueError('Response frame index must be 0..15')
    path = allowed(file)
    if path.stat().st_size > 8*1024**2:
        raise ValueError('Trace exceeds 8 MiB')
    events = list(iter_events(path, max_scan_bytes=8*1024**2))
    if not events or events[0].get('event') != 'run':
        raise ValueError('Missing native run')
    run = events[0]
    vocab = run.get('tokenizer', {}).get('vocab_size')
    if type(vocab) is not int or not 2 <= vocab <= 262144:
        raise ValueError('Snapshot vocabulary must be 2..262144 tokens')
    if (len(run.get('source_files', [])) != 1 or run.get('adapter_files') or
            run.get('gate_key_execution') or run.get('compact_path_execution') or
            run.get('interactive') or run.get('n_predict') != 0 or
            (frame_index is None and run.get('replay_token_ids')) or
            any(e.get('event') in ('debug_edit', 'debug_modify') for e in events)):
        raise ValueError('Use unedited, unadapted single-source prefill-only native traces')
    source = run['source_files'][0]
    model = allowed(source['path'])
    if source.get('stat') != source_stat(model):
        raise ValueError('Source changed since native capture or lacks stat binding')
    # Resolve every referenced file inside configured roots before shared readers.
    logits_path = allowed(str(path)+'.logits.bin')
    data_path = allowed(str(path)+'.data.bin')
    logits_limit = 1024**2 if frame_index is None else 16*1024**2
    if logits_path.stat().st_size > logits_limit or data_path.stat().st_size > 1024**2:
        raise ValueError('Snapshot payload exceeds bounded sidecar size')
    path, run, rows, sidecar, tokenizer = _read_index(path)
    if frame_index is None and len(rows) != 1:
        raise ValueError('Exactly one complete prefill prediction required')
    index = 0 if frame_index is None else frame_index
    if len(rows) > 16 or index >= len(rows):
        raise ValueError('Response trace frame count/index exceeds bound')
    states = _hidden_states(path, run)
    if len(states) != len(rows):
        raise ValueError('Exactly one complete final activation required')
    row = rows[index]
    a = states.get((row['phase'], row['input_position']))
    if a is None:
        raise ValueError('Final activation and logits positions differ')
    with sidecar.open('rb') as handle:
        handle.seek(row['offset_bytes'])
        z = list(_read_row(handle, row['vocab_size'], run['tensor_data_byte_order']))
    if not all(math.isfinite(x) for x in z):
        raise ValueError('Nonfinite logits')
    if source_stat(model) != source['stat']:
        raise ValueError('Source changed during snapshot reading')
    return {'path': path, 'run': run, 'model': model, 'activation': a, 'logits': z,
            'frame_index': index, 'frame': row,
            'tokenizer': tokenizer, 'files': [path, logits_path, data_path],
            'stats': {str(p): source_stat(p) for p in [path, logits_path, data_path, model]}}


def plan_output_weights(trace_file, target_token_id, preserve_trace_files, output, allowed,
                        margin=1., max_delta_l2=10., additional_edit_trace_files=None, _full=False):
    extra_edits = additional_edit_trace_files or []
    if (type(target_token_id) is not int or not math.isfinite(margin) or not 0 < margin <= 20 or
            not math.isfinite(max_delta_l2) or not 0 < max_delta_l2 <= 100 or
            1+len(preserve_trace_files)+len(extra_edits) > 16):
        raise ValueError('Invalid token, margin (0,20], norm bound (0,100], or >15 controls')
    snapshots = [_snapshot(file, allowed) for file in [trace_file, *extra_edits, *preserve_trace_files]]
    edit_count = 1+len(extra_edits)
    edit = snapshots[0]
    a, z = edit['activation'], edit['logits']
    if not 0 <= target_token_id < len(z):
        raise ValueError('Target token outside vocabulary')
    for other in snapshots[1:]:
        if (other['run']['source_files'] != edit['run']['source_files'] or
                other['tokenizer'] != edit['tokenizer'] or len(other['activation']) != len(a)):
            raise ValueError('Controls must share the exact source and tokenizer')
    competitor = max(v for i, v in enumerate(z) if i != target_token_id)
    boost = max(0., competitor+margin-z[target_token_id])
    boosts = [max(0., max(v for i, v in enumerate(s['logits']) if i != target_token_id)+margin-s['logits'][target_token_id])
              for s in snapshots[:edit_count]]
    if extra_edits:
        controls = snapshots[edit_count:]
        ordered = [*controls, *snapshots[:edit_count]]
        delta, geometry = solve_equalities([s['activation'] for s in ordered], [0.]*len(controls)+boosts)
    else:
        delta, geometry = solve_direction(a, [s['activation'] for s in snapshots[1:]], boost)
    norm = math.sqrt(dot(delta, delta))
    if norm > max_delta_l2:
        raise ValueError('Required coefficient norm exceeds bound; no clipping or silent relaxation')
    with GGUF(edit['model']) as model:
        try:
            tensor = model.tensor('output.weight')
            tied = False
        except ValueError:
            tensor = model.tensor('token_embd.weight')
            tied = True
        if tensor['dimensions'] != [len(a), len(z)] or tensor['type'] not in ('F32', 'F16'):
            raise ValueError('Only bounded dense F32/F16 output projections supported')
        count, size = len(a), tensor['type_size']
        offset = tensor['file_offset']+target_token_id*count*size
        with edit['model'].open('rb') as handle:
            handle.seek(offset)
            raw = handle.read(count*size)
        if len(raw) != count*size:
            raise ValueError('Truncated source output row')
        old = list(struct.unpack('<'+str(count)+('f' if size == 4 else 'e'), raw))
    try:
        new = [struct.unpack('<f', struct.pack('<f', x+d))[0] for x, d in zip(old, delta)]
    except (OverflowError, struct.error) as exc:
        raise ValueError('F32 coefficients overflow') from exc
    stored_delta = [y-x for x, y in zip(old, new)]
    effects = [dot(stored_delta, s['activation']) for s in snapshots]
    if (not all(math.isfinite(v) for v in new+effects) or
            any(abs(v-b) > 1e-4 for v, b in zip(effects[:edit_count], boosts)) or
            any(abs(v) > 1e-4 for v in effects[edit_count:])):
        raise ValueError('Stored F32 coefficients fail edit/preservation constraints')
    for snapshot in snapshots:
        for file, stat in snapshot['stats'].items():
            if source_stat(Path(file)) != stat:
                raise ValueError('Source or snapshot changed during planning')
    artifact = {'schema': 1, 'method': 'direct_output_nullspace_v1',
                'scope': 'Fixed recorded final activations only; native export and full response tests still required.',
                'training_applied': False, 'optimizer_used': False, 'gradient_used': False,
                'source': str(edit['model']), 'source_stat': source_stat(edit['model']),
                'source_output_tensor': tensor['name'], 'source_output_type': tensor['type'],
                'source_row_file_offset': offset, 'source_row_sha256': hashlib.sha256(raw).hexdigest(),
                'target_token_id': target_token_id, 'width': len(a), 'margin': margin,
                'max_delta_l2': max_delta_l2,
                'before_target_margin': z[target_token_id]-competitor,
                'predicted_target_margin': z[target_token_id]+effects[0]-competitor,
                'delta_l2': norm, 'geometry': geometry,
                'equations': ['p = component of activation orthogonal to protected activations',
                              'delta_row = required_logit_boost * p / dot(p, activation)'],
                'source_row': old, 'new_row_f32': new, 'stored_delta_row': stored_delta,
                'source_projection_reconstruction_residual': z[target_token_id]-dot(old, a),
                'requires_untied_output_materialization': tied,
                'destination_projection_type': 'F32', 'weights_applied': False,
                'native_effect_verified': False, 'full_answer_correctness_verified': False,
                'constraints': [{'role': 'edit' if i < edit_count else 'preserve',
                                 'trace': str(s['path']), 'run_id': s['run']['run_id'],
                                 'predicted_target_logit_delta': effects[i],
                                 'file_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in s['files']}}
                                for i, s in enumerate(snapshots)],
                'caveats': ['Preservation applies only to supplied fixed activations.',
                            'Quantization, matrix materialization and runtime kernels require new native verification.',
                            'The supplied target is not an independently verified correct answer.']}
    if extra_edits:
        artifact['joint_targets'] = [{'trace': str(s['path']), 'required_logit_delta': b,
                                     'predicted_target_margin': s['logits'][target_token_id]+effects[i]-max(v for j, v in enumerate(s['logits']) if j != target_token_id)}
                                    for i, (s, b) in enumerate(zip(snapshots[:edit_count], boosts))]
    if _full:
        return artifact
    output = Path(output)
    with output.open('x') as handle:
        json.dump(artifact, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return {key: value for key, value in artifact.items() if key not in ('source_row', 'new_row_f32', 'stored_delta_row')} | {
        'recording_file': str(output.resolve()), 'coefficient_count': len(new),
        'largest_coefficient_changes': sorted([{'column': i, 'before': old[i], 'after_f32': new[i],
                                               'delta': stored_delta[i]} for i in range(len(new))],
                                             key=lambda x: abs(x['delta']), reverse=True)[:8]}


def export_output_weights(recording_file, output, allowed):
    """Recompute the plan, then export one existing untied F32 output row.

    No adapter, format conversion, untie, tensor deletion or source overwrite.
    Unsupported shared/quantized projections are rejected explicitly.
    """
    recording = allowed(recording_file)
    if recording.stat().st_size > 2*1024**2:
        raise ValueError('Output plan exceeds 2 MiB')
    artifact = json.loads(recording.read_text())
    if artifact.get('method') != 'direct_output_nullspace_v1':
        raise ValueError('Expected a direct output coefficient plan')
    constraints = artifact.get('constraints', [])
    if not constraints or constraints[0].get('role') != 'edit' or any(c.get('role') not in ('edit', 'preserve') for c in constraints):
        raise ValueError('Invalid edit/preservation constraint roles')
    expected = plan_output_weights(constraints[0]['trace'], artifact['target_token_id'],
        [c['trace'] for c in constraints if c['role'] == 'preserve'], None, allowed,
        margin=artifact['margin'], max_delta_l2=artifact['max_delta_l2'],
        additional_edit_trace_files=[c['trace'] for c in constraints[1:] if c['role'] == 'edit'], _full=True)
    if artifact != expected:
        raise ValueError('Plan differs from independently recomputed coefficients or provenance')
    if artifact['requires_untied_output_materialization'] or artifact['source_output_type'] != 'F32':
        raise ValueError('Export currently requires an existing separate F32 output.weight; shared/F16 output needs materialization first')
    source = allowed(artifact['source'])
    output = Path(output).absolute()
    if output.resolve() == source:
        raise ValueError('Refuse source overwrite')
    width, offset = artifact['width'], artifact['source_row_file_offset']
    payload = struct.pack('<'+str(width)+'f', *artifact['new_row_f32'])
    source_stamp = source_stat(source)
    if source_stamp != artifact['source_stat']:
        raise ValueError('Source changed after plan reconstruction')
    # Stream only the declared row replacement. All other file bytes are copied
    # unchanged and audited against the source before atomic publication.
    with _output_model(output) as out:
        with source.open('rb') as original:
            remaining = offset
            while remaining:
                chunk = original.read(min(1024**2, remaining))
                if not chunk:
                    raise ValueError('Truncated source during export')
                out.write(chunk)
                remaining -= len(chunk)
            old = original.read(len(payload))
            if hashlib.sha256(old).hexdigest() != artifact['source_row_sha256']:
                raise ValueError('Source output row changed')
            out.write(payload)
            shutil.copyfileobj(original, out, 1024**2)
        out.flush()
        if source_stat(source) != source_stamp:
            raise ValueError('Source changed during export')
        # The temporary file remains private until the complete audit succeeds.
        out.seek(0)
        with source.open('rb') as original, os.fdopen(os.dup(out.fileno()), 'rb') as check:
            position = 0
            changed_bytes = 0
            while True:
                a, b = original.read(1024**2), check.read(1024**2)
                if len(a) != len(b):
                    raise ValueError('Export file size differs')
                if not a:
                    break
                for i, (x, y) in enumerate(zip(a, b)):
                    if x != y:
                        changed_bytes += 1
                        if not offset <= position+i < offset+len(payload):
                            raise ValueError('Collateral file-byte change')
                position += len(a)
        if source_stat(source) != source_stamp:
            raise ValueError('Source changed during export audit')
    return {'file': str(output.resolve()), 'source': str(source),
            'recording_file': str(recording), 'method': artifact['method'],
            'bytes': output.stat().st_size, 'changed_bytes': changed_bytes,
            'changed_tensor': 'output.weight', 'changed_row': artifact['target_token_id'],
            'all_other_file_bytes_identical': True, 'adapter_required': False,
            'native_effect_verified': False, 'full_answer_correctness_verified': False}
