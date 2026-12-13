"""Post-hoc control of the nonfinite Metal prefill on the temporary all-ones Qwen."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from gguf_debugger.reader import GGUF
from .design import HERE, MODEL, cases, digest, insist, sha
from .lab import BASE, LAB, V, preflight, read, save
from .ones import copy_model
from .trace import NATIVE


NAMES = ('ffn_gate-0', 'ffn_up-0', 'ffn_swiglu-0', 'ffn_out-0', 'result_norm')


def measure(folder, model, backend, prompt, replay=(), trace=True):
    """Keep complete counts, including NaNs and infinities, without choosing an invalid token."""
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp)/'measurement.jsonl'
        args = [NATIVE, '--model', model, '--prompt', prompt, '--output', dest, '--n-predict', '0',
                '--gpu-layers', '99' if backend == 'metal' else '0', '--threads', '4',
                '--save-logits', '--max-events', '512', '--samples', '0',
                '--max-tensor-bytes', '2097152', '--max-total-bytes', '67108864']
        if trace:
            for name in NAMES:
                args.extend(['--filter', name])
        else:
            args.append('--no-trace')
        if replay:
            args.append('--no-replay-compare')
            for token in replay:
                args.extend(['--replay-token', str(token)])
        p = subprocess.run(args, capture_output=True, timeout=120)
        insist(p.returncode == 0, p.stderr[-500:].decode(errors='replace'))
        events = [json.loads(row) for row in dest.read_bytes().splitlines()]
        header = events[0]
        ids = header['prompt_token_ids'] + header['replay_token_ids']
        insist(header['event'] == 'run' and events[-1]['status'] == 'completed', 'capture')
        offloaded = any(b['type'].startswith('MTL') and b['model_bytes'] > 0
                        for b in events[-2]['runtime_buffers'])
        insist(offloaded == (backend == 'metal'), 'device')
        z = np.fromfile(str(dest)+'.logits.bin', '<f4').reshape(-1, V)
        insist(len(z) == len(replay)+1, 'logit count')
        valid = np.isfinite(z).all(axis=1)
        data = dict(backend=backend, ids=ids, prefill=len(header['prompt_token_ids']),
                    rows=len(z), finite_rows=int(valid.sum()), nan=int(np.isnan(z).sum()),
                    inf=int(np.isinf(z).sum()), constant_rows=int((z[valid].min(1) == z[valid].max(1)).sum()),
                    last=float(z[-1, 0]) if valid[-1] else None)
        if trace:
            data['nodes'] = {}
            for name in NAMES:
                rows = [e for e in events if e['event'] == 'tensor' and e['name'] == name]
                insist(len(rows) == len(z), 'incomplete trace '+name)
                stats = [r['sample_stats'] for r in rows]
                insist(all(x['scope'] == 'whole_tensor' for x in stats), 'partial tensor')
                total = {k:sum(s[k] for s in stats) for k in ('count','finite_count','infinity_count','nan_count')}
                for field, op in (('min', min), ('max', max)):
                    total[field] = op((s[field] for s in stats if s[field] is not None), default=None)
                data['nodes'][name] = total
        return data


def scale_up(model, numerator):
    # Only the temporary copy. Use two exactly representable factors bracketing the half range.
    insist(numerator in (20, 21) and model.resolve() != BASE.resolve(), 'temporary variant')
    with GGUF(model) as src:
        items = [t for t in src.tensors(limit=1000)['items'] if t['name'].endswith('.ffn_up.weight')]
    insist(len(items) == 24 and all(t['type']=='F16' and t['n_elements']==4864*896 for t in items),
           'Qwen up projections')
    block = struct.pack('<e', numerator/256) * (4864*896)
    with model.open('r+b') as out:
        for t in items:
            out.seek(t['file_offset'])
            out.write(block)
        for t in items:
            out.seek(t['file_offset'])
            insist(out.read(len(block)) == block, 'unexpected contents')
    return sha(model)


def run():
    binding = preflight()
    v = cases('fit')[0]
    prompt = v['prompt']
    rows = {}
    files = {}
    with tempfile.TemporaryDirectory(dir=LAB, prefix='precision-') as name:
        folder = Path(name)
        model = folder/'temporary.gguf'
        files['ones'] = copy_model(model, 'ones')['sha256']
        insist(files['ones'] == read(HERE/'ones.json')['runs']['ones']['sha256'], 'same uniform file')
        rows['cpu'] = measure(folder, model, 'cpu', prompt)
        ids = rows['cpu']['ids']
        insist(len(ids) == 62 and prompt.startswith('<|im_start|>'), 'prompt')
        # The pinned Metal backend also has a few-row MMA implementation up to 16 rows.
        system = prompt.split('<|im_start|>user')[0]
        for n, text in [(1, '<|im_start|>'), (8, prompt.split(' only')[0]),
                        (9, prompt.split(' only')[0]+' only'), (16, system),
                        (17, system+'<|im_start|>'), (62, prompt)]:
            for trace in (True, False):
                k = 'metal_'+str(n)+('' if trace else '_plain')
                rows[k] = r = measure(folder, model, 'metal', text, ids[n:], trace)
                insist(r['ids'] == ids and r['prefill'] == n, 'unaligned tokens')
                print(k, r['finite_rows'], '/', r['rows'], r['last'], flush=True)
        for factor in (20, 21):
            key = 'up_'+str(factor)
            files[key] = scale_up(model, factor)
            for backend in ('cpu', 'metal'):
                rows[key+'_'+backend] = r = measure(folder, model, backend, prompt)
                insist(r['ids'] == ids, 'different prompts')
                print(key, backend, r['nodes']['ffn_swiglu-0']['max'], r['last'], flush=True)
    for r in rows.values():
        insist(r.pop('ids') == ids, 'tokens')
    insist(sha(BASE)==MODEL, 'base changed')
    return dict(binding, program=sha(__file__), trace_binary=sha(NATIVE), original=MODEL,
                first_trial=sha(HERE/'ones.json'), id=v['id'], prompt_sha256=digest(prompt),
                tokens=ids, temporary_models=files, runs=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE/'precision.json')
    args = p.parse_args()
    insist(not args.out.exists(), 'choose a new path for the report')
    print(save(args.out, run()))
