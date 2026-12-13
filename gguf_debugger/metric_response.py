"""Closed-form minimum response in a declared calibration metric.

Preserve A*s=b exactly; minimize s.T*G*s with
G=I+strength*mean(unit(c).T*unit(c)). No gradient or iterative optimizer.
Calibration constrains directions softly and is not a semantic guarantee.
"""
import math
from .output_inverse import solve_equalities


def solve_metric_response(vectors,responses,calibration_vectors,strength=1000.,*,max_constraints=64,max_width=128):
    try:import numpy as np
    except ImportError as exc:raise ValueError('Metric response requires optional NumPy numerics') from exc
    if type(max_constraints) is not int or not (1 <= max_constraints <= 96 or max_constraints == 128):
        raise ValueError('Metric equality capacity must be an integer1..96 or explicit128')
    if (not isinstance(vectors,list) or not vectors or not isinstance(vectors[0],list) or
        not isinstance(calibration_vectors,list) or not 1<=len(calibration_vectors)<=16 or
        not isinstance(responses,list) or len(vectors)!=len(responses) or len(vectors)>max_constraints or
        type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=1000):
        raise ValueError('Use equalities within declared capacity,1..16 calibration rows and strength0..1000')
    if type(max_width) is not int or max_width not in (128,512):raise ValueError('Metric max_width must be128(default) or explicit512')
    width=len(vectors[0])
    if not 1<=width<=max_width:raise ValueError(f'Metric width must be1..{max_width}')
    for row in vectors+calibration_vectors:
        if (not isinstance(row,list) or len(row)!=width or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e6 for x in row)):
            raise ValueError('Use bounded finite equal-width activation rows')
    if any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1e6 for x in responses):raise ValueError('Invalid responses')
    a=np.asarray(vectors,dtype=np.float64);c=np.asarray(calibration_vectors,dtype=np.float64)
    lengths=np.linalg.norm(c,axis=1)
    if np.any(lengths<1e-12):raise ValueError('Calibration rows must have nonzero norm')
    c=c/lengths[:,None];g=np.eye(width)+strength*(c.T@c)/len(c);lower=np.linalg.cholesky(g)
    transformed=np.linalg.solve(lower,a.T).T
    t,geometry=solve_equalities(transformed.tolist(),responses,max_constraints=max_constraints)
    s=np.linalg.solve(lower.T,np.asarray(t));baseline,bg=solve_equalities(vectors,responses,max_constraints=max_constraints)
    baseline=np.asarray(baseline);residual=float(np.max(np.abs(a@s-np.asarray(responses))))
    if residual>1e-6 or not np.isfinite(s).all():raise ValueError('Original metric equality residual exceeds1e-6')
    objective=float(s@g@s);base_objective=float(baseline@g@baseline)
    if objective>base_objective+1e-8*max(1.,base_objective):raise ValueError('Metric objective exceeds feasible baseline')
    return s.tolist(),{'joint_rank':geometry['joint_rank'],'joint_constraint_count':len(vectors),'calibration_rows':len(c),
        'calibration_strength':strength,'metric_condition_number':float(np.linalg.cond(g)),'equality_residual_max_abs':residual,
        'objective':objective,'baseline_objective':base_objective,'calibration_response_rms':float(np.sqrt(np.mean((c@s)**2))),
        'baseline_calibration_response_rms':float(np.sqrt(np.mean((c@baseline)**2))),
        'solution_l2':float(np.linalg.norm(s)),'baseline_solution_l2':float(np.linalg.norm(baseline)),
        'scope':'Exact equalities and minimum declared quadratic response metric, not unique/global model repair or semantic preservation.',
        'gradient_used':False,'optimizer_used':False,'training_applied':False}
