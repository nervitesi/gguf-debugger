"""Algebraic multi-row response plans, including the actual EOS/EOT token.

Each edited output row has zero response on the other target-token contexts.
This prevents row edits from invalidating one another's predicted margins.
Final activations must remain fixed: export is limited to untied F32 readout.
The sequence is supplied via teacher-forced native replay, not learned by SGD.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct

from .output_inverse import _snapshot, dot, solve_equalities
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_response_weights(edit_trace_files, preserve_trace_files, output, allowed,
                          margin=1., max_row_delta_l2=10., _full=False):
    if (not edit_trace_files or len(edit_trace_files)+len(preserve_trace_files) > 16 or
            not math.isfinite(margin) or not 0 < margin <= 20 or
            not math.isfinite(max_row_delta_l2) or not 0 < max_row_delta_l2 <= 100):
        raise ValueError('Use edit trajectories, <=16 traces, margin (0,20] and row norm bound (0,100]')
    points, traces = [], []
    source, signature, tokenizer, width, vocab = None, None, None, None, None
    for role, files in [('edit', edit_trace_files), ('preserve', preserve_trace_files)]:
        for file in files:
            first = _snapshot(file, allowed, frame_index=0)
            run = first['run']
            length = 1+len(run['replay_token_ids'])
            if len(points)+length > 16:
                raise ValueError('Response plan exceeds sixteen total prediction constraints')
            if source is None:
                source, signature, tokenizer = first['model'], run['source_files'], first['tokenizer']
                width, vocab = len(first['activation']), len(first['logits'])
            if first['model'] != source or run['source_files'] != signature or first['tokenizer'] != tokenizer:
                raise ValueError('Every trajectory must use the exact same source and tokenizer')
            terminal = run.get('eot_token_id', -1)
            if terminal < 0:
                terminal = run.get('eos_token_id', -1)
            if role == 'edit' and not 0 <= terminal < vocab:
                raise ValueError('A valid recorded EOS/EOT is required')
            targets = [*run['replay_token_ids'], terminal] if role == 'edit' else [None]*length
            trace_points = []
            for index, target in enumerate(targets):
                point = first if index == 0 else _snapshot(file, allowed, frame_index=index)
                if len(point['activation']) != width or len(point['logits']) != vocab:
                    raise ValueError('Incompatible activation/vocabulary dimensions')
                point.update(role=role, target=target)
                points.append(point)
                trace_points.append({'frame_index': index, 'phase': point['frame']['phase'],
                                     'input_position': point['frame']['input_position'], 'target_token_id': target})
            traces.append({'trace': str(first['path']), 'role': role, 'run_id': run['run_id'],
                           'response_token_ids': targets if role == 'edit' else None,
                           'file_sha256': {str(p): _digest(p) for p in first['files']}, 'points': trace_points})
    targets = sorted({p['target'] for p in points if p['role'] == 'edit'})
    if any(type(t) is not int or not 0 <= t < vocab for t in targets):
        raise ValueError('Response targets outside vocabulary')
    with GGUF(source) as model:
        try:
            tensor = model.tensor('output.weight')
        except ValueError as exc:
            raise ValueError('Response plans require a separate output.weight, not shared embeddings') from exc
        if tensor['type'] != 'F32' or tensor['dimensions'] != [width, vocab]:
            raise ValueError('Response plans currently require an existing untied F32 output matrix')
        terminals = {model._meta_scalar(key) for key in ('tokenizer.ggml.eos_token_id', 'tokenizer.ggml.eot_token_id')}
        for trace in traces:
            if trace['role'] == 'edit' and trace['response_token_ids'][-1] not in terminals:
                raise ValueError('Recorded terminal token does not match source tokenizer metadata')
            if trace['role'] == 'edit' and any(token in terminals for token in trace['response_token_ids'][:-1]):
                raise ValueError('EOS/EOT may appear only at the end of a desired response')
    rows, effects_by_token = [], {}
    # All unchanged-activation equalities enter the solve together. In particular,
    # a row that emits EOS must not steal the earlier content-token prediction.
    for target in targets:
        boosts = [max(0., max(z for i, z in enumerate(p['logits']) if i != target)+margin-p['logits'][target])
                  if p['role'] == 'edit' and p['target'] == target else 0. for p in points]
        # Put zero constraints first; then solve all CPU/Metal target states.
        order = sorted(range(len(points)), key=lambda i: boosts[i] != 0)
        delta, geometry = solve_equalities([points[i]['activation'] for i in order], [boosts[i] for i in order])
        norm = math.sqrt(dot(delta, delta))
        if norm > max_row_delta_l2:
            raise ValueError(f'Required norm exceeds bound for target row {target}')
        offset = tensor['file_offset']+target*width*4
        with source.open('rb') as handle:
            handle.seek(offset)
            raw = handle.read(width*4)
        if len(raw) != width*4:
            raise ValueError('Truncated output row')
        old = list(struct.unpack('<'+str(width)+'f', raw))
        try:
            new = [struct.unpack('<f', struct.pack('<f', w+d))[0] for w, d in zip(old, delta)]
        except (OverflowError, struct.error) as exc:
            raise ValueError('Response coefficients overflow F32') from exc
        stored = [n-w for n, w in zip(new, old)]
        effects = [dot(stored, p['activation']) for p in points]
        if not all(math.isfinite(x) for x in new+effects) or any(abs(v-b) > 1e-4 for v, b in zip(effects, boosts)):
            raise ValueError('Stored F32 response coefficients fail constraints')
        rows.append({'target_token_id': target, 'file_offset': offset, 'source_row_sha256': hashlib.sha256(raw).hexdigest(),
                     'source_row': old, 'new_row_f32': new, 'stored_delta_row': stored,
                     'delta_l2': norm, 'geometry': geometry})
        effects_by_token[target] = effects
    predictions = []
    for index, point in enumerate(points):
        deltas = {t: effects_by_token[t][index] for t in targets}
        if point['role'] == 'edit':
            target = point['target']
            competitor = max(z+deltas.get(i, 0.) for i, z in enumerate(point['logits']) if i != target)
            predicted_margin = point['logits'][target]+deltas[target]-competitor
            if predicted_margin < margin-2e-4:
                raise ValueError('Combined row edits fail sequence margin')
        else:
            predicted_margin = None
            if max(map(abs, deltas.values())) > 1e-4:
                raise ValueError('Combined row edits fail preservation')
        predictions.append({'role': point['role'], 'trace': str(point['path']),
                            'frame_index': point['frame_index'], 'target_token_id': point['target'],
                            'predicted_target_margin': predicted_margin,
                            'predicted_logit_deltas': {str(t): value for t, value in deltas.items()}})
    for point in points:
        for file, stamp in point['stats'].items():
            if source_stat(Path(file)) != stamp:
                raise ValueError('Source/trajectory changed during response planning')
    artifact = {'schema': 1, 'method': 'direct_output_response_v1', 'source': str(source),
                'source_stat': source_stat(source), 'margin': margin, 'max_row_delta_l2': max_row_delta_l2,
                'width': width, 'vocab_size': vocab, 'traces': traces, 'rows': rows,
                'predictions': predictions, 'training_applied': False, 'optimizer_used': False,
                'weights_applied': False, 'native_effect_verified': False,
                'full_answer_correctness_verified': False,
                'scope': 'Fixed teacher-forced trajectories including source EOS/EOT; full greedy responses and unseen contexts require separate evaluation.'}
    if _full:
        return artifact
    with Path(output).open('x') as handle:
        json.dump(artifact, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return _summary(artifact) | {'recording_file': str(Path(output).resolve())}


def _summary(artifact):
    result = {key: value for key, value in artifact.items() if key != 'rows'}
    result['rows'] = [{key: value for key, value in row.items() if key not in
                       ('source_row', 'new_row_f32', 'stored_delta_row')} for row in artifact['rows']]
    return result


def export_response_weights(recording_file, output, allowed):
    recording = allowed(recording_file)
    if recording.stat().st_size > 8*1024**2:
        raise ValueError('Response plan exceeds 8 MiB')
    artifact = json.loads(recording.read_text())
    if artifact.get('method') != 'direct_output_response_v1':
        raise ValueError('Expected a direct response coefficient plan')
    traces = artifact['traces']
    if any(t.get('role') not in ('edit', 'preserve') for t in traces):
        raise ValueError('Invalid response trace roles')
    expected = plan_response_weights([t['trace'] for t in traces if t['role'] == 'edit'],
        [t['trace'] for t in traces if t['role'] == 'preserve'], None, allowed,
        margin=artifact['margin'], max_row_delta_l2=artifact['max_row_delta_l2'], _full=True)
    if artifact != expected:
        raise ValueError('Response plan differs from recomputed coefficients/provenance')
    source = allowed(artifact['source'])
    output = Path(output).absolute()
    if output.resolve() == source:
        raise ValueError('Refuse source overwrite')
    rows = sorted(artifact['rows'], key=lambda row: row['file_offset'])
    ranges = [(r['file_offset'], r['file_offset']+artifact['width']*4) for r in rows]
    stamp = source_stat(source)
    if stamp != artifact['source_stat']:
        raise ValueError('Source changed after response plan reconstruction')
    with _output_model(output) as out:
        with source.open('rb') as original:
            for row in rows:
                remaining = row['file_offset']-original.tell()
                if remaining < 0:
                    raise ValueError('Overlapping output rows')
                while remaining:
                    data = original.read(min(1024**2, remaining))
                    if not data:
                        raise ValueError('Source truncated during response export')
                    out.write(data)
                    remaining -= len(data)
                raw = original.read(artifact['width']*4)
                if hashlib.sha256(raw).hexdigest() != row['source_row_sha256']:
                    raise ValueError('Source response row changed')
                out.write(struct.pack('<'+str(artifact['width'])+'f', *row['new_row_f32']))
            shutil.copyfileobj(original, out, 1024**2)
        out.flush()
        out.seek(0)
        changed = 0
        position = 0
        with source.open('rb') as original, os.fdopen(os.dup(out.fileno()), 'rb') as check:
            while True:
                a, b = original.read(1024**2), check.read(1024**2)
                if len(a) != len(b):
                    raise ValueError('Response export size differs')
                if not a:
                    break
                if a != b:
                    for i, (x, y) in enumerate(zip(a, b)):
                        if x != y:
                            changed += 1
                            if not any(start <= position+i < end for start, end in ranges):
                                raise ValueError('Collateral byte change outside response rows')
                position += len(a)
        if source_stat(source) != stamp:
            raise ValueError('Source changed during response export')
    return {'file': str(output.resolve()), 'source': str(source), 'bytes': output.stat().st_size,
            'recording_file': str(recording), 'changed_rows': [r['target_token_id'] for r in rows],
            'changed_bytes': changed, 'all_other_file_bytes_identical': True,
            'adapter_required': False, 'native_effect_verified': False, 'full_answer_correctness_verified': False}
