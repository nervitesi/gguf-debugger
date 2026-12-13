"""Numerical identifiability of one unrounded linear response factor.

A*s=b; G=I+lambda*mean(unit(c).T*unit(c)). A metric selects a minimum,
not a uniquely data-identified vector. Bounds use an explicitly declared
relative objective slack and do not constitute serialized model candidates.
"""
import math


def _numpy():
    try:import numpy as np
    except ImportError as exc:raise ValueError('Identifiability requires optional NumPy numerics') from exc
    return np


def response_identifiability(vectors,responses,solution,calibration=None,strength=1000.,relative_slack=.05,query=None,top_k=16,*,max_constraints=96):
    np=_numpy();calibration=[] if calibration is None else calibration
    if type(max_constraints) is not int or max_constraints not in (96,128):raise ValueError('Identifiability max_constraints must be96(default) or explicit128')
    if (not isinstance(vectors,list) or not 1<=len(vectors)<=max_constraints or not isinstance(vectors[0],list) or
        not 1<=len(vectors[0])<=512 or not isinstance(calibration,list) or len(calibration)>16 or
        type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=1000 or
        type(relative_slack) not in (int,float) or not math.isfinite(relative_slack) or not 0<=relative_slack<=1 or
        type(top_k) is not int or not 1<=top_k<=64):raise ValueError(f'Use1..{max_constraints} rows,width1..512,<=16 calibration rows,strength0..1000,relative_slack0..1,top_k1..64')
    width=len(vectors[0])
    def row(v,n):
        if not isinstance(v,list) or len(v)!=n or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e6 for x in v):raise ValueError('Use bounded finite equal-width vectors')
    for v in vectors+calibration:row(v,width)
    row(responses,len(vectors));row(solution,width)
    if query is not None:row(query,width)
    a=np.asarray(vectors,dtype=float);b=np.asarray(responses,dtype=float);actual=np.asarray(solution,dtype=float);g=np.eye(width)
    if calibration:
        c=np.asarray(calibration,dtype=float);lengths=np.linalg.norm(c,axis=1)
        if np.any(lengths<1e-12):raise ValueError('Calibration rows must have nonzero norm')
        c=c/lengths[:,None];g+=strength*(c.T@c)/len(c)
    lower=np.linalg.cholesky(g);transformed=np.linalg.solve(lower,a.T).T
    u,s,vt=np.linalg.svd(transformed,full_matrices=True);cutoff=float(s[0])*1e-12 if len(s) else 0.;rank=int(np.count_nonzero(s>cutoff));basis=vt[:rank];null_basis=vt[rank:]
    minimum_t=basis.T@((u[:,:rank].T@b)/s[:rank]) if rank else np.zeros(width)
    minimum=np.linalg.solve(lower.T,minimum_t)
    equality=float(np.max(np.abs(a@minimum-b)));actual_equality=float(np.max(np.abs(a@actual-b)));distance=float(np.max(np.abs(actual-minimum)))
    if max(equality,actual_equality)>1e-6:raise ValueError('Incompatible numerical equalities or recorded solution')
    if distance>1e-5:raise ValueError('Recorded solution is not the independently reconstructed minimum metric response')
    minimum_objective=float(minimum_t@minimum_t);actual_objective=float(actual@g@actual);extra=relative_slack*minimum_objective;radius=math.sqrt(extra)
    if abs(actual_objective-minimum_objective)>1e-8*max(1.,minimum_objective):raise ValueError('Recorded response metric objective differs')
    inverse_lower=np.linalg.solve(lower,np.eye(width));null_map=null_basis.T@(null_basis@inverse_lower) if rank<width else np.zeros_like(inverse_lower)
    variances=np.sum(null_map*null_map,axis=0);half_widths=radius*np.sqrt(variances)
    discarded=float(s[rank]) if rank<len(s) else 0.;relaxed_residual_bound=discarded*radius
    if equality+relaxed_residual_bound>1e-6:raise ValueError('Numerical nullspace cannot certify equality tolerance at this budget')
    result={'coordinate_count':width,'constraint_rows':len(vectors),'numerical_rank':rank,'nullity':width-rank,'relative_rank_threshold':1e-12,
        'retained_condition_number':float(s[0]/s[rank-1]) if rank else None,'largest_discarded_singular_value':discarded,
        'minimum_metric_objective':minimum_objective,'recorded_metric_objective':actual_objective,'relative_objective_slack':relative_slack,
        'objective_budget':minimum_objective+extra,'extra_objective_budget':extra,'minimum_solution_max_abs_difference':distance,
        'minimum_equality_residual':equality,'recorded_equality_residual':actual_equality,'nullspace_equality_residual_bound':relaxed_residual_bound,
        'retained_system_identifies_entire_response':rank==width,'top_coordinates':[],
        'numerical_equality_tolerance':1e-6,'scope':'One factor, others fixed. Individual extrema for the retained-SVD unrounded equality model under a metric budget; original equalities checked to1e-6. Not exhaustive bounds for all tolerance-feasible/rounded weight matrices. Coordinate endpoints are not jointly attainable. No native/model/semantic guarantee.'}
    order=sorted(range(width),key=lambda j:(-float(half_widths[j]),j))[:min(top_k,width)]
    for j in order:result['top_coordinates'].append({'index':j,'minimum_response_coefficient':float(minimum[j]),'recorded_response_coefficient':float(actual[j]),'half_width':float(half_widths[j]),'interval':[float(minimum[j]-half_widths[j]),float(minimum[j]+half_widths[j])]})
    if query is not None:
        q=np.asarray(query,dtype=float);whitened=np.linalg.solve(lower,q);free=null_basis.T@(null_basis@whitened) if rank<width else np.zeros_like(whitened)
        total=float(np.linalg.norm(whitened));unconstrained=float(np.linalg.norm(free));center=float(q@minimum);spread=radius*unconstrained;identified=unconstrained<=1e-10*max(1.,total)
        witnesses=[]
        for sign in (-1,1):
            t=minimum_t+sign*radius*free/unconstrained if unconstrained>0 else minimum_t.copy();candidate=np.linalg.solve(lower.T,t)
            residual=float(np.max(np.abs(a@candidate-b)));objective=float(t@t);value=float(q@candidate);expected=center+sign*spread
            if residual>1e-6 or objective>minimum_objective+extra+1e-8*max(1.,minimum_objective+extra) or abs(value-expected)>1e-8*max(1.,abs(expected)):raise ValueError('Query endpoint certificate fails numerical gates')
            witnesses.append({'sign':sign,'equality_residual':residual,'metric_objective':objective,'query_response':value})
        result['query']={'minimum_response':center,'recorded_response':float(q@actual),'interval':[center-spread,center+spread],'half_width':spread,
            'whitened_norm':total,'unconstrained_component_norm':unconstrained,'constrained_energy_fraction':max(0.,min(1.,1-(unconstrained/total)**2)) if total else 1.,
            'retained_system_identifies_query':bool(identified),'identification_tolerance':1e-10,'zero_query':total==0,
            'interval_zero_due_to_budget':spread==0 and not identified,'endpoint_certificates':witnesses}
    return result
