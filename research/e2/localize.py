"""Fit probes on fit; select one attention site on development, never on test."""
import argparse
from collections import Counter
import math
import re
import statistics

import numpy as np

from .design import HERE, SEED, insist, registered, sha
from .lab import N, gap, read, save
from .observe import load, location


def ridge(x, y, reg=.01):
    """Primal coefficients, with unpenalized intercept and scaled dual ridge."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mean = x.mean(axis=0)
    z = x-mean
    gram = z @ z.T
    penalty = reg * np.trace(gram)/len(x)
    insist(np.isfinite(penalty) and penalty>0, 'degenerate design')
    gram.flat[::len(x)+1] += penalty
    w = z.T @ np.linalg.solve(gram, y-y.mean(axis=0))
    return w, y.mean(axis=0) - mean @ w


def labels(n):
    rng = np.random.default_rng(SEED)
    signs = np.ones((n//2, 100))
    signs[:,1:] = rng.choice([-1,1],(n//2,99))
    return np.stack((signs,-signs), axis=1).reshape(n,100)


def probe(fit, evaluate, y):
    w, intercept = ridge(fit, y)
    score = evaluate @ w + intercept
    # Ties count as half, including for stand-alone name features.
    ordered = np.sign(score[::2] - score[1::2])
    correct = np.sign(score) * np.tile([1,-1],len(evaluate)//2)[:,None]
    return (ordered.mean(axis=0)+1)*.5, (correct.mean(axis=0)+1)*.5, score[:,0]


def surface(fit, held, names=False):
    """No activations. Vocabulary and feature columns learned only on fit."""
    def features(v):
        if names:
            return Counter([v['function_name'], *v['arguments'], str(v['suffix'])])
        words = re.findall(r'\w+', v['spec'].lower())
        return Counter(words + ['last_'+words[-1]] + list(zip(words, words[1:])))
    cols = list(dict.fromkeys(k for v in fit for k in features(v)))
    def data(rows):
        return np.array([[c[k] for k in cols] for c in map(features, rows)], dtype=float)
    return data(fit), data(held)


def stats(fit, held, y):
    order, acc, vals = probe(fit, held, y)
    return dict(order=float(order[0]), accuracy=float(acc[0]), null_mean=float(order[1:].mean()),
                null_p95=float(np.quantile(order[1:],.95)), scores=vals.tolist()), order[1:]


def intervention(rows, idx):
    base = np.array([gap(r['frames'][-1]) for r in rows])
    swap = np.array([gap(r['swap'][idx]['swap']) for r in rows])
    noise = np.array([gap(r['swap'][idx]['noise']) for r in rows])
    direction = np.tile([1,-1],len(rows)//2)
    gain = direction * (base-swap)
    null = direction * (base-noise)
    delta = gain-null
    return dict(effect=float(delta.mean()), toward=float(gain.mean()), random=float(null.mean()),
                first=float(gain[::2].mean()), second=float(gain[1::2].mean()),
                both=int(np.sum((gain[::2]>0)&(gain[1::2]>0))),
                changed_sign=int(np.sum(swap*base<0)), matched_norm=[r['swap'][idx]['norm'] for r in rows],
                swapped=swap.tolist(), noise=noise.tolist())


def select(nodes):
    choices = [(idx, n) for idx,n in enumerate(nodes[:N]) if n['fork']['order']>=.75]
    fallback = not choices
    if fallback:
        choices = list(enumerate(nodes[:N]))
    return max(choices, key=lambda a: (a[1]['patch']['effect'],-a[0]))[0], fallback


def analyze(split, backend):
    key = registered()
    insist((split,backend) in (('dev','cpu'),('test','cpu'),('test','metal')), 'partition')
    f, _, xf = load('fit','cpu')
    t, rows, x = load(split,backend)
    y = labels(len(f))
    nodes, null = [], []
    for i in range(2*N):
        start, _ = stats(xf[:,0,i], x[:,0,i], y)
        fork, perm = stats(xf[:,1,i], x[:,1,i], y)
        null.append(perm)
        nodes.append(dict(site='kqv_out' if i<N else 'l_out', layer=i%N, start=start,
                          fork=fork, patch=intervention(rows,i)))
    baselines = {kind: stats(*surface(f,t,kind=='names'), y)[0] for kind in ('names','words')}
    if split == 'dev':
        layer, fallback = select(nodes)
    else:
        dev = read(HERE/'dev-cpu.json')
        layer, fallback = dev['layer'], dev['fallback']
    report = dict(registration=key, split=split, backend=backend, layer=layer, fallback=fallback,
                  controls=baselines, nodes=nodes, ids=[v['id'] for v in t],
                  device=rows[0]['device'], gaps=[gap(r['frames'][-1]) for r in rows],
                  sham=[gap(r['sham']) for r in rows],
                  null_max_p95=float(np.quantile(np.max(null, axis=0),.95)),
                  receipts=[sha(location(s,b)/'receipt.json') for s,b in [('fit','cpu'),(split,backend)]])
    save(HERE/f'{split}-{backend}.json',report)
    for i in range(2*N):
        n = nodes[i]
        p = n['patch']
        print(n['site'], n['layer'], *(round(v,5) for v in
              (n['start']['order'],n['fork']['order'],n['fork']['accuracy'],
               p['toward'],p['random'],p['effect'],p['first'],p['second'])),p['both'])
    print('chosen layer', layer, 'fallback',fallback,'null-max p95',report['null_max_p95'],
          'surface',[(k,v['order']) for k,v in baselines.items()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['dev','test'])
    parser.add_argument('backend', choices=['cpu','metal'])
    args = parser.parse_args()
    analyze(args.split,args.backend)
