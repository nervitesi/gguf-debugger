"""Re-estimate an unknown rank-2 map from paired activation recordings only."""
import numpy as np

from .adapter import export
from .design import HERE, SEED, cases, insist, sha
from .lab import W, read, save
from .seal import SEALED, verify_seal
from .trace import INVERSE, X, Y, LAYER, capture


def solve(x,d,rank=2,rcond=1e-6):
    """Truncated pseudoinverse followed by rank-r projection in the observation space."""
    insist(x.ndim==d.ndim==2 and len(x)==len(d) and 1<=rank<=min(*x.shape,d.shape[1]),'shape')
    u,s,vt=np.linalg.svd(x.astype(float),full_matrices=False)
    keep=s>s[0]*rcond
    r=int(keep.sum())
    insist(r>=rank,'insufficient independent states')
    projected=u[:,:r].T @ d
    left,values,right=np.linalg.svd(projected,full_matrices=False)
    root=np.sqrt(values[:rank])
    a=(vt[:r].T @ (left[:,:rank]/s[:r,None])*root).T
    b=right[:rank].T * root
    info=dict(rows=len(x),rank_x=r,cutoff=rcond,kept_condition=float(s[0]/s[r-1]),
              response_singular_values=values[:6].tolist())
    return a,b,info


def rel(actual,reference):
    norm=np.linalg.norm(reference)
    insist(norm>0,'zero norm')
    return float(np.linalg.norm(actual-reference)/norm)


def load_fit():
    root=INVERSE/'fit'
    doc=read(root/'receipt.json')
    insist(doc['sealed']==verify_seal() and doc['program']==sha(HERE/'trace.py'), 'reverse trace manifest')
    xs,ds=[],[]
    for v in cases('fit'):
        paths=[root/k for k in ('before','after')]
        receipts=[p/(v['id']+'.receipt') for p in paths]
        insist([sha(f) for f in receipts]==doc['files'][v['id']],'source not collected')
        before,after=[capture(v,p,'cpu',adapters,False) for p,adapters in
                      zip(paths, [[],[SEALED/'trained.gguf']])]
        insist(before['tokens']==after['tokens'] and np.array_equal(before[X],after[X]),'inputs')
        xs.append(before[X].astype(float))
        ds.append(after[Y].astype(float)-before[Y].astype(float))
    return np.concatenate(xs), np.concatenate(ds)


def recover():
    x,d=load_fit()
    # No LoRA factors enter the solve. Write the new GGUF before comparing to the teacher.
    a,b,report=solve(x,d)
    a,b=a.astype('<f4'),b.astype('<f4')
    out=INVERSE/'inverse.gguf'
    adapter=dict(a=a.ravel().tolist(),b=b.ravel().tolist(),sha256=export(out,LAYER,a.ravel(),b.ravel()))
    reconstructed= b.astype(float) @ a.astype(float)
    teacher=read(HERE/'weights.json')['adapters']['trained']
    ref_a=np.asarray(teacher['a']).reshape(2,W)
    ref_b=np.asarray(teacher['b']).reshape(W,2)
    truth=ref_b @ ref_a
    opposite=(-ref_b).ravel().tolist()
    negative=dict(a=teacher['a'],b=opposite,sha256=export(INVERSE/'negative.gguf',LAYER,teacher['a'],opposite))
    # A and B have an arbitrary change of basis. Compare operators, never raw factor coordinates.
    report.update(layer=LAYER,reference_sha256=teacher['sha256'],source=sha(INVERSE/'fit/receipt.json'),
                  output_sha256=adapter['sha256'],relative_product_error=rel(reconstructed,truth),
                  relative_fit_error=rel(x @ reconstructed.T,d),native_roundoff=rel(x @ truth.T,d))
    from .observe import load
    _,_,held=load('dev','cpu')
    outside=held[:,:,LAYER].reshape(-1,W)
    report.update(development_states=len(outside),
                  relative_held_effect_error=rel(outside @ reconstructed.T,outside @ truth.T))
    save(HERE/'inverse-weights.json',dict(layer=LAYER,adapters=dict(inverse=adapter,negative=negative)))
    save(HERE/'inverse-fit.json',report)
    print(report)


if __name__ == '__main__':
    recover()
