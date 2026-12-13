"""Closed-form rank-constrained ridge on paired demonstration effects."""
import numpy as np

from gguf_debugger.reader import GGUF
from .design import HERE, insist, sha
from .factors import tensor, write_candidate
from .features import DST, data
from .lab import BASE, LAB, W, preflight, save
from .localize import ridge


def reduced_rank(x, y, weights, reg=.01, rank=2):
    """Minimize ||D^(1/2)(XAB-Y)||² + lambda ||AB||² under rank(AB) <= r."""
    insist(len(x)==len(y)==len(weights) and np.all(weights>0) and reg>=0, 'invalid weights')
    x = x.astype(float)*np.sqrt(weights[:,None])
    y = y.astype(float)*np.sqrt(weights[:,None])
    gram = x.T@x
    penalty = reg*np.trace(gram)/len(gram)
    gram.flat[::len(gram)+1] += penalty
    l = np.linalg.cholesky(gram)
    u,s,vt = np.linalg.svd(np.linalg.solve(l,x.T@y),full_matrices=False)
    insist(s[0]>0, 'zero target')
    root = np.sqrt(s[:rank])
    a = (np.linalg.solve(l.T,u[:,:rank])*root).T
    b = vt[:rank].T*root
    return a,b,dict(lambda_abs=float(penalty),rank_energy=float(np.sum(s[:rank]**2)/np.sum(s**2)),
                    singular_values=s[:6].tolist())


def differences(rows):
    x = np.concatenate([r['x'] for r in rows]).astype(float)
    delta = np.concatenate([r['example']-r['x'] for r in rows]).astype(float)
    mask = np.concatenate([np.arange(len(r['x']))==r['pos'] for r in rows])
    forks = delta[mask]
    insist(len(forks)==96 and x.shape==delta.shape, 'missing fit pairs')
    for s,t in zip(rows[:96:2],rows[1:96:2]):
        insist(s['id'].removesuffix('-first')==t['id'].removesuffix('-second') and
               s['pos']==t['pos'] and s['pos']>=0, 'unpaired fork')
    forks = forks.reshape(-1,2,W)
    delta[mask] = (forks-forks.mean(axis=1,keepdims=True)).reshape(-1,W)
    return x,delta,mask


def fit():
    receipt = preflight()
    layer,rows = data()
    x,delta,mask = differences(rows)
    with GGUF(BASE) as f:
        wo = tensor(f,f'blk.{layer}.attn_output.weight').astype(float)
    target = delta @ wo.T
    weights = np.where(mask,4.,1.)
    a,b,info = reduced_rank(x,target,weights)
    info.update(states=len(x),fork_states=int(mask.sum()),layer=layer, reg=.01)
    detector,intercept = ridge(x,mask.astype(float))
    detector = detector.astype('<f4')
    scores = x @ detector + intercept
    gate = dict(detector=detector.tolist(),intercept=float(intercept),
                positive=int(np.sum(scores[mask]>=.5)),negative=int(np.sum(scores[~mask]>=.5)))
    save(LAB/'detector.json',gate)
    results = {}
    for number,scale in enumerate([.5,1.,2.]):
        pred = (x@a.T)@(b*scale).T
        residual = float(np.linalg.norm((pred-target)*np.sqrt(weights[:,None])) /
                         np.linalg.norm(target*np.sqrt(weights[:,None])))
        params = dict(scale=scale,relative_weighted_residual=residual)
        name = f'direct-{number}'
        results[name] = dict(params,sha256=write_candidate(name,layer,a,b*scale,params))
    report = dict(receipt,train_sha256=sha(DST/'receipt.json'),solver=info,candidates=results,
                  detector=dict(on_fork=gate['positive'],elsewhere=gate['negative'],sha256=sha(LAB/'detector.json')))
    save(HERE/'direct-fit.json',report)
    print(report)


if __name__ == '__main__':
    fit()
