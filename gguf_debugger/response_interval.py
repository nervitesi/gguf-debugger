"""Bounded scalar inequalities for a source-derived readout direction.

Intersect slope[j] * response >= required[point][j], response >= 0.
Select a declared positive interior cushion; never search model responses.
"""
import math


def solve_response_interval(slopes,requirements,cushion=1.):
    if (not isinstance(slopes,list) or not slopes or not isinstance(requirements,list) or
        not 1<=len(requirements)<=48 or len(slopes)*len(requirements)>16_000_000 or
        type(cushion) not in (int,float) or not math.isfinite(cushion) or not 0<cushion<=10):
        raise ValueError('Use1..48 finite constraint rows,<=16M scalar constraints and cushion(0,10]')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in slopes):raise ValueError('Nonfinite/invalid slopes')
    lower=0.;upper=math.inf;lo=hi=None;positive=negative=zero=0
    for i,row in enumerate(requirements):
        if not isinstance(row,list) or len(row)!=len(slopes):raise ValueError('Use equal-width required-gap rows')
        for j,(s,r) in enumerate(zip(slopes,row)):
            if type(r) not in (int,float) or not math.isfinite(r):raise ValueError('Nonfinite/invalid required gap')
            if abs(s)<=1e-12:
                zero+=1
                if r>0:raise ValueError('Zero-slope competitor has unmet required gap')
                continue
            bound=r/s
            if not math.isfinite(bound):raise ValueError('Nonfinite scalar bound')
            if s>0:
                positive+=1
                if bound>lower:lower=bound;lo={'point':i,'competitor_index':j}
            else:
                negative+=1
                if bound<upper:upper=bound;hi={'point':i,'competitor_index':j}
    if upper<=lower:raise ValueError('No positive interior in source-derived response interval')
    response=lower+min(cushion,(upper-lower)/2) if math.isfinite(upper) else lower+cushion
    if not math.isfinite(response) or response<=lower or response>=upper:raise ValueError('No representable positive response cushion')
    for row in requirements:
        for s,r in zip(slopes,row):
            actual=s*response
            if not math.isfinite(actual) or actual<r:raise ValueError('Selected response fails scalar inequality')
    return response,{'lower_bound':lower,'upper_bound':upper if math.isfinite(upper) else None,'lower_active':lo,'upper_active':hi,
        'positive_slope_constraints':positive,'negative_slope_constraints':negative,'zero_slope_constraints':zero,
        'constraint_count':len(slopes)*len(requirements),'cushion':cushion,'selection_policy':'lower+min(cushion,half_interval_width); lower+cushion if unbounded',
        'gradient_used':False,'optimizer_used':False,'training_applied':False}
