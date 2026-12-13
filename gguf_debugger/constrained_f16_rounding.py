"""Simultaneous binary F16 bracketing under fixed-activation constraints.

Optional SciPy profile; no native execution/model I/O, no gradient or new F64
fit. A feasible incumbent is not an independently proven global optimum.
"""
import math


def bracket(values):
    import numpy as np
    v=np.asarray(values,dtype=float)
    if v.ndim!=1 or not 1<=len(v)<=4096 or not np.isfinite(v).all() or np.max(np.abs(v))>65504:
        raise ValueError('One finite F16-range vector of width1..4096 required')
    near=v.astype('<f2');f=near.astype(float)
    lo=np.where(f>v,np.nextafter(near,np.float16(-np.inf),dtype=np.float16),near).astype('<f2')
    hi=np.where(f<v,np.nextafter(near,np.float16(np.inf),dtype=np.float16),near).astype('<f2')
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():raise ValueError('Finite enclosing F16 cells required')
    return lo,hi,near


def plan_rounding(activations,original_row,ideal_row,protected,base_margin,
                  native_target,native_best_other,native_winner,row_id):
    import numpy as np
    from scipy.optimize import milp,Bounds,LinearConstraint
    if not isinstance(activations,list) or not 2<=len(activations)<=512 or not isinstance(activations[0],list):raise ValueError('Explicit2..512source rows required')
    width=len(activations[0]);count=len(activations)
    if not 1<=width<=4096 or count*width>524288:raise ValueError('Bounded source geometry required')
    vectors=[original_row,ideal_row,base_margin,native_target,native_best_other]
    expected=[width,width,count,count,count]
    if any(not isinstance(v,list) or len(v)!=n for v,n in zip(vectors,expected)):raise ValueError('Exact finite vector shapes required')
    for v in [*activations,*vectors]:
        if not isinstance(v,list) or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e12 for x in v):raise ValueError('Finite bounded real numbers required')
    if any(len(v)!=width for v in activations):raise ValueError('Rectangular activations required')
    if not isinstance(protected,list) or len(protected)!=count or any(type(v) is not bool for v in protected) or not any(protected) or all(protected):raise ValueError('Both explicit boolean source roles required')
    if type(row_id) is not int or not 0<=row_id<262144 or not isinstance(native_winner,list) or len(native_winner)!=count or any(type(v) is not int or not 0<=v<262144 for v in native_winner):raise ValueError('Bounded integer native IDs required')
    H=np.asarray(activations,dtype=float);old=np.asarray(original_row,dtype=float);ideal=np.asarray(ideal_row,dtype=float);mask=np.asarray(protected)
    if np.max(np.abs(old))>65504 or not np.array_equal(old.astype('<f2').astype(float),old):raise ValueError('Original cells must already be exact F16')
    lo,hi,near=bracket(ideal);step=hi.astype(float)-lo.astype(float)
    norm_bound=float(np.linalg.norm(ideal-old)+np.linalg.norm(np.maximum(abs(lo.astype(float)-ideal),abs(hi.astype(float)-ideal))))
    if norm_bound>10:raise ValueError('Entire bracketing box must have certified triangle norm bound<=10')
    base=H@(lo.astype(float)-old);margin=np.asarray(base_margin,dtype=float);nt=np.asarray(native_target);nb=np.asarray(native_best_other);ids=np.asarray(native_winner)
    lower=np.where(mask,-.001,1.-margin);upper=np.where(mask,.001,np.inf)
    lower=np.where(mask & (ids==row_id),np.maximum(lower,nb-nt+1e-6),lower)
    upper=np.where(mask & (ids!=row_id),np.minimum(upper,nb-nt-1e-6),upper)
    nearest_bit=(near.astype(float)==hi.astype(float)) & (step>0)
    cost=np.where(nearest_bit,-1.,1.);cost[step==0]=0.
    # Compiled HiGHS output on fd1 would corrupt stdio JSON-RPC.
    options={'time_limit':30.,'node_limit':2000,'mip_rel_gap':0.,'presolve':True,'disp':False}
    result=milp(cost,integrality=np.ones(width),bounds=Bounds(np.zeros(width),(step>0).astype(float)),
                constraints=LinearConstraint(1000.*H*step[None,:],1000.*(lower-base),1000.*(upper-base)),options=options)
    raw=getattr(result,'x',None)
    report={'method':'simultaneous_binary_F16_bracketing_v141','solver_status':int(result.status),'solver_message':str(result.message),
        'solver_reported_optimal':bool(result.status==0),'independently_proven_global_optimal':False,
        'options':options,'variables':width,'source_roles':count,'protected_roles':int(mask.sum()),'edit_roles':int((~mask).sum()),
        'norm_box_upper_bound':norm_bound,'stored_values':None,'source_checks_pass':False,'new_F64_fits':0,'model_files_read_or_written':False,
        'native_response_proven':False,'complete_reply_correctness_proven':False,'scope':'Supplied arrays only, not native provenance. One finite-time binary solve over enclosing floor/ceil F16 cells, not all F16 weights. No retry/gradient/model export. Accept only actual recomputed finite/integer/norm/protected-drift/edit-margin/predicted-native-winner checks; solver metadata is not independent optimality proof.'}
    for field in ('fun','mip_gap','mip_dual_bound','mip_node_count'):
        value=getattr(result,field,None);report[field]=float(value) if value is not None and math.isfinite(value) else None
    if result.status not in (0,1) or raw is None:return report
    x=np.asarray(raw,dtype=float)
    if x.shape!=(width,) or not np.isfinite(x).all() or np.max(abs(x-np.rint(x)))>1e-6 or np.any(x< -1e-6) or np.any(x>1+1e-6):return report
    bits=np.rint(x).astype(int)
    if np.any(bits[step==0]):return report
    stored=np.where(bits,hi,lo).astype('<f2');effect=H@(stored.astype(float)-old);changed=nt+effect
    checks={'finite_F16':bool(np.isfinite(stored).all()),'delta_norm':bool(np.linalg.norm(stored.astype(float)-old)<=10.),
        'protected_drift':bool(np.max(abs(effect[mask]))<=.001),'edit_margins':bool(np.min((margin+effect)[~mask])>=1.),
        'protected_native_winners':bool(np.all(np.where(ids[mask]==row_id,changed[mask]>nb[mask],changed[mask]<nb[mask])))}
    report.update(checks=checks,source_checks_pass=all(checks.values()),rounding_flips=int(np.count_nonzero(stored.view('<u2')!=near.view('<u2'))),
                  protected_drift_max_abs=float(np.max(abs(effect[mask]))),minimum_edit_nominal_margin=float(np.min((margin+effect)[~mask])),stored_delta_l2=float(np.linalg.norm(stored.astype(float)-old)),binary_choices=bits.tolist())
    if report['source_checks_pass']:report['stored_values']=stored.astype(float).tolist()
    return report


def serve():
    from typing import Any
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    server=FastMCP('gguf-debugger-constrained-F16-rounding-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_plan_constrained_f16_rounding(activations:list[list[float]],original_row:list[float],ideal_row:list[float],protected:list[bool],base_margin:list[float],native_target:list[float],native_best_other:list[float],native_winner:list[int],row_id:int)->dict[str,Any]:
        """One optional-SciPy binary solve chooses floor/ceil F16 cells simultaneously; <=512source rows,width4096,cells524288. Max30s/2000nodes, protecteddrift<=.001,editnominalmargin>=1,rownorm<=10,predictednativewinnerspreserved. Minimize flips from nearest-even; feasible timeout incumbent allowed only after fresh source checks. Supplied arrays only; no native provenance/model I/O/export/global-optimality/generalization guarantee. Experimental standalone profile, not main MCP."""
        return plan_rounding(activations,original_row,ideal_row,protected,base_margin,native_target,native_best_other,native_winner,row_id)
    server.run(transport='stdio')


if __name__=='__main__':serve()
