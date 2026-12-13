"""Bounded source-only decode calibration diagnostics; never derive weights.

Each trajectory contains prediction states from prefill through natural EOS.
Case-balanced metrics give each trajectory the same total mass, irrespective
of answer length. Counterfactual replay states must be labelled by the caller.
"""
from __future__ import annotations
import numpy as np


def matching_prediction_frames(reference_ids,actual_ids):
    for values in (reference_ids,actual_ids):
        if not isinstance(values,list) or not 1<=len(values)<=64 or any(type(v) is not int or not 0<=v<262144 for v in values):raise ValueError('Use1..64bounded integer token IDs')
    for i,(before,after) in enumerate(zip(reference_ids,actual_ids)):
        if before!=after:return i+1  # This prediction still has the same input prefix.
    return min(len(reference_ids),len(actual_ids))


def calibration_metrics(trajectories,strength=1000.):
    if not isinstance(trajectories,list) or not 1<=len(trajectories)<=16 or type(strength) not in (int,float) or not np.isfinite(strength) or not 0<=strength<=1e6:raise ValueError('Bounded calibration trajectories/strength required')
    rows=[np.asarray(x,dtype=float) for x in trajectories]
    if any(x.ndim!=2 or not 2<=len(x)<=64 or not 1<=x.shape[1]<=512 or not np.isfinite(x).all() or np.max(np.abs(x))>1e6 for x in rows) or len({x.shape[1] for x in rows})!=1:raise ValueError('Matching finite2..64frame trajectories of at most512features required')
    lengths=[np.linalg.norm(x,axis=1) for x in rows]
    if any(np.min(n)<=1e-12 for n in lengths):raise ValueError('Nonzero calibration states required')
    units=[x/n[:,None] for x,n in zip(rows,lengths)];width=rows[0].shape[1];identity=np.eye(width);count=len(rows)
    prefill=np.array([x[0] for x in units]);all_rows=np.concatenate(units);decode=np.concatenate([x[1:] for x in units])
    means={'prefill':prefill.T@prefill/count,'trajectory_balanced':sum((x.T@x/len(x) for x in units),np.zeros((width,width)))/count,'decode_balanced':sum((x[1:].T@x[1:]/(len(x)-1) for x in units),np.zeros((width,width)))/count,'token_pooled':all_rows.T@all_rows/len(all_rows)}
    metrics={name:identity+float(strength)*value for name,value in means.items()}
    _,s,v=np.linalg.svd(prefill,full_matrices=False);keep=s>s[0]*1e-12;projector=v[keep].T@v[keep]
    escaped=[np.sum((x[1:]-x[1:]@projector)**2,axis=1) for x in units]
    ds=np.linalg.svd(decode,compute_uv=False);alls=np.linalg.svd(all_rows,compute_uv=False)
    report={'trajectories':count,'frames':len(all_rows),'prefill_frames':count,'decode_frames':len(decode),'width':width,'strength':float(strength),'prefill_rank':int(keep.sum()),'decode_rank':int(np.count_nonzero(ds>ds[0]*1e-12)),'all_frames_rank':int(np.count_nonzero(alls>alls[0]*1e-12)),'trajectory_lengths':[len(x) for x in rows],'decode_fraction_outside_prefill_span_by_trajectory':[x.tolist() for x in escaped],'case_balanced_decode_fraction_outside_prefill_span':float(np.mean([np.mean(x) for x in escaped])),'scope':'Normalized source activation coverage, not semantic correctness, fitted weights or model improvement.'}
    return metrics,report


def matrix_energy(delta,left_metric,input_metric):
    d=np.asarray(delta,dtype=float);c=np.asarray(left_metric,dtype=float);g=np.asarray(input_metric,dtype=float)
    if d.ndim!=2 or not 1<=d.shape[0]<=1024 or not 1<=d.shape[1]<=512 or c.shape!=(d.shape[0],d.shape[0]) or g.shape!=(d.shape[1],d.shape[1]) or any(not np.isfinite(x).all() or np.max(np.abs(x),initial=0)>1e6 for x in (d,c,g)) or not np.allclose(c,c.T,rtol=0,atol=1e-10) or not np.allclose(g,g.T,rtol=0,atol=1e-10):raise ValueError('Finite matching bounded matrix and symmetric metrics required')
    try:lc=np.linalg.cholesky(c);lg=np.linalg.cholesky(g)
    except np.linalg.LinAlgError as exc:raise ValueError('Positive definite metrics required') from exc
    transformed=lc.T@d@lg
    return float(np.sum(transformed*transformed))
