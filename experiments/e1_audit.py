"""Independent E1 replay reader. No native calls and no collector extraction code."""
import hashlib
import json
from pathlib import Path

import numpy as np

WIDTH = 896
VOCAB = 151936
EOS = 151645
MAX_LOGIT_ERROR = .001  # Same tolerance as the V150 source audit.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expect(row, **values):
    for key, value in values.items():
        require(key in row and type(row[key]) is type(value) and row[key] == value,
                f"Invalid or missing {key} in {row.get('event', 'receipt')}")


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stat(path):
    s = Path(path).stat()
    return {'device': s.st_dev, 'inode': s.st_ino, 'mtime_ns': s.st_mtime_ns, 'ctime_ns': s.st_ctime_ns}


def binding(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f'Missing file or unexpected link: {path.name}')
    before = stat(path)
    digest = sha(path)
    require(before == stat(path), f'File changed while reading: {path.name}')
    return {'sha256': digest, 'stat': before}


def read(path):
    require(path.is_file() and not path.is_symlink(), f'Missing file or unexpected link: {path.name}')
    return json.loads(path.read_text())


def write_new(path, data):
    text = json.dumps(data, indent=1, allow_nan=False)
    with path.open('x') as out:
        out.write(text + '\n')


def files(d, stem):
    return (d / (stem + '.jsonl'), d / (stem + '.jsonl.logits.bin'), d / (stem + '.jsonl.data.bin'),
            d / (stem + '.log'), d / 'captures' / (stem + '.npz'))


def verify_outputs(d, stems, outputs):
    """The schedule determines exact paths. Never follow a manifest-provided path."""
    root = d / 'captures'
    require(root.is_dir() and not root.is_symlink(), 'Missing or redirected captures directory')
    paths = [path for stem in stems for path in files(d, stem)]
    require(len(paths) == len(set(paths)) and set(outputs) == {str(p) for p in paths},
            'Incomplete or unexpected output manifest')
    observed = {p for p in d.iterdir() if p.suffix in ('.log', '.jsonl', '.bin', '.npz')}
    require(observed | set(root.iterdir()) == set(paths), 'Missing or extra capture files')
    for p in paths:
        require(binding(p) == outputs[str(p)], f'Output SHA/stat mismatch: {p.name}')


def check_run(d, expected_count):
    protocol, freeze, attempt, results = [read(d / f'{name}.json')
                                          for name in ('protocol', 'freeze', 'attempt', 'results')]
    protocol_sha = sha(d / 'protocol.json')
    expect(freeze, protocol_sha256=protocol_sha, directory=str(d), expected_captures=expected_count)
    expect(attempt, protocol_sha256=protocol_sha, freeze_sha256=sha(d / 'freeze.json'),
           expected_captures=expected_count)
    expect(results, status='completed', protocol_sha256=protocol_sha,
           attempt_sha256=sha(d / 'attempt.json'), native_attempted=expected_count,
           native_completed=expected_count)
    require(isinstance(results.get('outputs'), dict), 'Missing outputs')
    return protocol, results


def check_cache(cache, states, labels):
    with np.load(cache, allow_pickle=False) as z:
        require(sorted(z.files) == ['H', 'labels'], 'Expected exactly H and labels')
        for key, expected in (('H', states), ('labels', labels)):
            array = z[key]
            require(array.dtype == expected.dtype and array.shape == expected.shape
                    and array.tobytes() == expected.tobytes(), f'Cached {key} differs from native evidence')


def raw_states(trace, model, prompt_ids, desired, head):
    """Walk the expected batches and replay positions, independently of frame_states()."""
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    require(len(events) >= 5 and prompt_ids and desired and desired[-1] == EOS, 'Incomplete E1 replay')
    header, measurement, end = events[0], events[-2], events[-1]
    n, replay = len(desired), desired[:-1]
    batches = (len(prompt_ids) + 63) // 64
    tensor_count = batches + n - 1
    data_file = trace.name + '.data.bin'
    logit_file = trace.name + '.logits.bin'
    expect(header, event='run', backend_selection='CPU', model=str(model), source_file=str(model),
           prompt_token_count=len(prompt_ids), prompt_token_ids=prompt_ids, replay_token_ids=replay,
           filters=['result_norm'], save_tensor_data=True, data_file=data_file, logits_file=logit_file,
           batch_size=64, ctx_size=512, threads=4, gpu_layers_requested=0, n_predict=0,
           interactive=False, adapter_files=[], tracing_enabled=True, sampling='fixed_tokens',
           eos_token_id=EOS, tensor_data_byte_order='little', full_model_execution=True)
    require(header.get('run_id') and header.get('source_files') == [
        {'path': str(model), 'size_bytes': model.stat().st_size, 'stat': stat(model)}],
        'Native source identity differs')
    expect(end, event='summary', status='completed', stop_reason='replay_complete',
           generated_tokens=0, replayed_tokens=n - 1, tensor_events=tensor_count,
           tensor_omissions={}, captured_bytes=tensor_count * WIDTH * 4, persisted_bytes=tensor_count * WIDTH * 4)
    expect(measurement, event='measurement', activation_sidecar_bytes=tensor_count * WIDTH * 4,
           logits_sidecar_bytes=n * VOCAB * 4)
    expect(measurement.get('evaluation', {}), prefill_tokens=len(prompt_ids), decode_tokens=n - 1,
           tracing=True)
    require(len(events) == 3 + n + tensor_count, 'Unexpected number of trace events')
    offset = 1
    for j in range(tensor_count):
        phase = 'prefill' if j < batches else 'decode'
        frame = j - batches + 1
        position = len(prompt_ids) - 1 + frame
        expect(events[offset], event='tensor', name='result_norm', phase=phase, dtype='f32',
               shape=[WIDTH, 1, 1, 1], data_file=data_file, run_id=header['run_id'],
               decode_position=position if frame > 0 else None,
               event_index=j, data_offset_bytes=j * WIDTH * 4,
               captured_bytes=WIDTH * 4, capture_partial=False)
        offset += 1
        if frame >= 0:
            expect(events[offset], event='logits', phase=phase, offset_bytes=frame * VOCAB * 4,
                   vocab_size=VOCAB, input_position=position,
                   input_token_id=prompt_ids[-1] if frame == 0 else replay[frame - 1])
            offset += 1
    data, logits = trace.parent / data_file, trace.parent / logit_file
    require(data.stat().st_size == tensor_count * WIDTH * 4
            and logits.stat().st_size == n * VOCAB * 4, 'Invalid sidecar length')
    raw = np.fromfile(data, dtype='<f4').reshape(tensor_count, WIDTH)
    scores = np.fromfile(logits, dtype='<f4').reshape(n, VOCAB)
    require(np.isfinite(raw).all() and np.isfinite(scores).all(), 'Non-finite states or logits')
    states = raw[batches - 1:].copy()
    labels = np.asarray(desired, dtype='<i8')
    # Bind the data sidecar to two native logits per frame, even when the target loses.
    checked = np.column_stack((labels, scores.argmax(axis=1)))
    predicted = np.einsum('ij,ikj->ik', states.astype(np.float64), head.rows(checked))
    error = float(np.max(np.abs(predicted - np.take_along_axis(scores, checked, axis=1))))
    require(error <= MAX_LOGIT_ERROR, 'Selected native logits inconsistent with the model and states')
    return header['run_id'], states, labels, error


def reconstruct(d, variants, model, head, results):
    # Rebuild both schedules here instead of accepting the paths/counts chosen by the collector.
    jobs = [(v, mode, f"{v['id']}-{mode}") for v in variants for mode in ('plain', 'in_context')]
    stems = [stem for _, _, stem in jobs]
    verify_outputs(d, stems, results['outputs'])
    data = {'plain': {}, 'in_context': {}}
    ids = set()
    frames = 0
    worst = 0.
    for v, mode, stem in jobs:
        path, _, _, _, cache = files(d, stem)
        prompt = v['prompt_token_ids' if mode == 'plain' else 'in_context_prompt_token_ids']
        labels = v['desired_token_ids_including_EOS']
        require(labels == v['in_context_desired_token_ids_including_EOS'], 'Inconsistent target')
        run_id, states, tokens, error = raw_states(path, model, prompt, labels, head)
        require(run_id not in ids, 'Reused native capture')
        ids.add(run_id)
        check_cache(cache, states, tokens)
        data[mode][v['id']] = (states, tokens)
        frames += len(tokens)
        worst = max(worst, error)
    receipt = {'status': 'verified_native_captures', 'captures': len(ids), 'frames': frames,
               'files': len(results['outputs']), 'max_selected_logit_error': worst,
               'raw_states_equal_to_npz': True, 'counts': {k: len(v) for k, v in data.items()}}
    return receipt, data, stems
