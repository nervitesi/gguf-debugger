"""Read the sealed Fresh24 files once. Never load a model or generate a token."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
VOCAB = 151936


def check(ok, where):
    if not ok:
        raise ValueError(f'Fresh24 mismatch at {where}')


def checked_bytes(directory, name, hashes):
    # Check and use the exact same bytes, including for the float arrays.
    data = (directory / name).read_bytes()
    check(hashlib.sha256(data).hexdigest() == hashes[name], name)
    return data


def capture(directory, hashes, group, index, backend, task, row):
    stem = f'{group}-{index:02d}-{backend}'
    log = checked_bytes(directory, stem + '.log', hashes)
    if backend == 'Metal':
        check(b'offloaded 25/25 layers to GPU' in log, stem + ' offload')
    trace = checked_bytes(directory, stem + '.jsonl', hashes)
    events = [json.loads(line) for line in trace.splitlines()]
    header = events[0]
    prompt = task['prompt_token_ids']
    check(header['prompt_token_ids'] == prompt and not header['replay_token_ids']
          and header['sampling'] == 'greedy_argmax' and header['n_predict'] == 64
          and header['gpu_layers_requested'] == (99 if backend == 'Metal' else 0)
          and events[-1]['status'] == 'completed', stem + ' configuration')
    frames = [e for e in events if e['event'] == 'logits']
    tokens = [e for e in events if e['event'] == 'token']
    ids = row['token_ids']
    data = checked_bytes(directory, stem + '.jsonl.logits.bin', hashes)
    check(len(frames) == len(tokens) == len(ids) and len(data) == 4 * VOCAB * len(ids),
          stem + ' dimensions')
    z = np.frombuffer(data, dtype='<f4').reshape(len(ids), VOCAB)
    check(np.isfinite(z).all() and z.argmax(axis=1).tolist() == ids, stem + ' greedy')
    for j, (frame, token) in enumerate(zip(frames, tokens)):
        check(frame['vocab_size'] == VOCAB and frame['offset_bytes'] == j * VOCAB * 4
              and frame['phase'] == ('prefill' if j == 0 else 'decode')
              and frame['input_token_id'] == (ids[j-1] if j else prompt[-1])
              and frame['input_position'] == len(prompt) + j - 1
              and token['position'] == len(prompt) + j and token['token_id'] == ids[j]
              and token['is_eog'] == (j == len(ids) - 1 and row['stop_reason'] == 'eog')
              and token['logit'] == float(z[j, ids[j]]), f'{stem} step {j+1}')
    answer = b''.join(bytes(t['piece_bytes']) for t in tokens if not t['is_eog'])
    check(answer.hex() == row['completion_hex'] and answer.decode() == row['completion'],
          stem + ' answer')
    return ids, tokens, z


def compare(task, left_key, right_key, left, right, edited=None):
    """Report only the first split, whose *input* is still shared."""
    a, ta, za = left
    b, tb, zb = right
    split = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    check(split is not None or len(a) == len(b), task + ' unmatched stop')
    rows = len(a) if split is None else split + 1
    if edited is not None:
        # Keep the uint32 view so that a signed zero change is visible too.
        diff = za[:rows].view('<u4') != zb[:rows].view('<u4')
        diff[:, edited] = False
        check(not diff.any(), task + ' unedited output coordinates')
    if split is None:
        return rows, None
    ids = [a[split], b[split]]
    pieces = [t[split]['piece'] for t in (ta, tb)]
    scores = [[float(v) for v in z[split, ids]] for z in (za, zb)]
    return rows, {
        'task': task, 'left': list(left_key), 'right': list(right_key), 'step_1based': rows,
        'token_ids_left_right': ids, 'pieces_left_right': pieces, 'logits_by_side': scores,
        'margin_left_minus_right': [x - y for x, y in scores],
        'edited_winners': None if edited is None else [x in edited for x in ids],
    }


def inspect(directory):
    plan = json.loads((HERE / 'plan.json').read_bytes())
    tasks = json.loads(checked_bytes(HERE, 'tasks.json', {'tasks.json': plan['tasks_sha256']}))
    report = json.loads((HERE / 'outcomes.json').read_bytes())
    groups, backends = plan['groups_order'], plan['backends_order']
    rows = {(r['model'], r['backend'], r['task']): r for r in report['all_outcomes']}
    check(len(rows) == len(report['all_outcomes']) == 96, 'case count')
    hashes = {}
    for group in groups:
        receipt = json.loads((HERE / f'{group}-checkpoint.json').read_bytes())
        check(receipt['protocol_sha256'] == plan['protocol_sha256']
              and receipt['model_sha256'] == plan['model_sha256'][group]
              and len(receipt['outputs']) == 96, group + ' receipt')
        hashes.update(receipt['outputs'])
    check(len(hashes) == 288, 'distinct file count')
    by_backend, by_model = [], []
    total = generated = 0
    for i, task in enumerate(tasks):
        name = task['name']
        traces = {}
        for group in groups:
            for backend in backends:
                row = rows[group, backend, name]
                traces[group, backend] = capture(directory, hashes, group, i, backend, task, row)
                generated += len(row['token_ids'])
            left, right = (group, 'CPU'), (group, 'Metal')
            _, change = compare(name, left, right, traces[left], traces[right])
            if change:
                by_backend.append(change)
        for backend in backends:
            for control, edited in report['edited_rows_vs_candidate'].items():
                left, right = (control, backend), ('candidate', backend)
                common, change = compare(name, left, right, traces[left], traces[right], edited)
                total += common
                if change:
                    by_model.append(change)
    check(total == report['all_unedited_shared_input_FULL_byte_exact_rows'], 'common rows')
    return {
        'protocol_sha256': plan['protocol_sha256'], 'verified_files': len(hashes),
        'greedy_steps': generated, 'vocab': VOCAB, 'unedited_exact_shared_rows': total,
        'backend_first_differences': by_backend, 'candidate_first_differences': by_model,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Directory with the 288 original files')
    parser.add_argument('--print', action='store_true', dest='show', help='Print JSON instead of comparing')
    args = parser.parse_args()
    result = inspect(args.directory)
    if args.show:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        check(result == json.loads((HERE / 'forks.json').read_bytes()), 'published first differences')
        print('Verified', result['verified_files'], 'files and', result['greedy_steps'], 'greedy steps.')
