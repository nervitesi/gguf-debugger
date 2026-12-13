"""Collect paired states and single-token replacements with no donor KV transfer."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from .design import HERE, SEED, cases, digest, insist, sha
from .lab import BACKENDS, LAB, N, Worker, gap, preflight, read, save


def location(split, backend):
    return LAB/'atlas'/f'{split}-{backend}'


def capture(split, backend):
    insist(split in ('fit', 'dev', 'test') and backend in BACKENDS, 'unknown set')
    binding = preflight()
    if split == 'test':
        from .seal import verify_seal
        binding['frozen'] = verify_seal()
    else:
        insist(backend == 'cpu', 'fit and development localization are CPU only')
    dst = location(split, backend)
    dst.mkdir(parents=True, exist_ok=True)
    tasks = [x for x in cases(split) if x['family'] == 'near']
    header = dict(binding, split=split, backend=backend, tasks=digest(tasks),
                  observe=sha(__file__), driver=sha(HERE/'lab.py'))
    if (dst/'header.json').exists():
        insist(read(dst/'header.json') == header, 'cannot mix captures')
    else:
        save(dst/'header.json', header)
    records = {}
    with Worker(backend, 'inspect') as runner:
        for i in range(0, len(tasks), 2):
            pair = tasks[i:i+2]
            paths = [dst/(v['id']+'.json') for v in pair]
            if not all(path.exists() for path in paths):
                origin = [runner.fork(v, True) for v in pair]
                insist(origin[0][0]['replay'] == origin[1][0]['replay'], 'different reference prefixes')
                for k, (v, path) in enumerate(zip(pair, paths)):
                    if path.exists():
                        continue
                    initial, states = origin[k]
                    if split != 'fit':
                        donor = origin[1-k][1][-1]
                        result, again = runner.fork(v, True, donor=donor.tolist(), seed=SEED+i+k)
                        insist(np.array_equal(again, states) and result['frames']==initial['frames'],
                               'repeat drift ' + v['id'])
                        insist(result['sham']==initial['frames'][-1], 'KV rewind drift ' + v['id'])
                        final = result['swap'][-1]['swap']
                        target = origin[1-k][0]['frames'][-1]
                        insist(final['top']==target['top'] and abs(gap(final)-gap(target))<2e-5,
                               'last residual did not reproduce donor')
                    else:
                        result = initial
                    state_path = dst/(v['id']+'.npy')
                    with state_path.open('xb') as f:
                        np.save(f, states, allow_pickle=False)
                    result.update(device=runner.info['device'], id=v['id'], state_sha256=sha(state_path))
                    save(path, result)
            for path, v in zip(paths, pair):
                row = read(path)
                insist(row['id']==v['id'] and row['state_sha256']==sha(path.with_suffix('.npy')),
                       'changed capture')
                records[v['id']] = sha(path)
            print(split, backend, len(records), '/', len(tasks), flush=True)
    save(dst/'receipt.json', dict(header_sha256=sha(dst/'header.json'), files=records))


def load(split, backend):
    dst = location(split, backend)
    receipt = read(dst/'receipt.json')
    tasks = [x for x in cases(split) if x['family']=='near']
    insist(receipt['header_sha256']==sha(dst/'header.json') and
           read(dst/'header.json')['tasks']==digest(tasks), 'atlas partition')
    rows, xs = [], []
    for v in tasks:
        file = dst/(v['id']+'.json')
        insist(receipt['files'][v['id']]==sha(file), 'record changed')
        d = read(file)
        state = file.with_suffix('.npy')
        insist(d['state_sha256']==sha(state), 'states changed')
        z = np.load(state, allow_pickle=False)
        insist(z.shape == (2, 2*N, 896) and np.isfinite(z).all(), 'shape or data')
        xs.append(z)
        rows.append(d)
    return tasks, rows, np.stack(xs).astype('float64')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=['fit','dev','test'])
    p.add_argument('backend', choices=BACKENDS)
    args = p.parse_args()
    capture(args.split, args.backend)
