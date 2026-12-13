"""Bounded joint F64 inverse from explicit activation/response source arrays."""
import math


def solve_joint_readout_response(activations,requested_responses,protected,row_ids,maximum_row_delta_l2=10.):
    import numpy as np
    if not isinstance(activations,list) or not 2<=len(activations)<=512 or not isinstance(activations[0],list):raise ValueError('Require2..512 explicit source activation rows')
    count=len(activations);width=len(activations[0])
    if not 1<=width<=4096 or count*width>524288:raise ValueError('Bounded width4096/sourcecells524288 required')
    if not isinstance(row_ids,list) or not 1<=len(row_ids)<=64 or any(type(v) is not int or not 0<=v<262144 for v in row_ids) or any(a>=b for a,b in zip(row_ids,row_ids[1:])):
        raise ValueError('Require1..64 strictly increasing bounded output token IDs')
    columns=len(row_ids)
    if not isinstance(protected,list) or len(protected)!=count or any(type(v) is not bool for v in protected) or not any(protected) or all(protected):
        raise ValueError('Exact boolean source roles, at least one protected and one edit, required')
    if not isinstance(requested_responses,list) or len(requested_responses)!=count:raise ValueError('One explicit response row per source activation required')
    for matrix,length,bound in ((activations,width,1e12),(requested_responses,columns,1e6)):
        for row in matrix:
            if not isinstance(row,list) or len(row)!=length or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>bound for v in row):
                raise ValueError('Rectangular bounded finite real source arrays required')
    if any(any(v!=0 for v in row) for row,preserve in zip(requested_responses,protected) if preserve):raise ValueError('Every protected requested response must be zero in every output column')
    if type(maximum_row_delta_l2) not in (int,float) or not math.isfinite(maximum_row_delta_l2) or not 0<maximum_row_delta_l2<=1e6:raise ValueError('Positive finite row norm cap<=1e6 required')
    H=np.asarray(activations,dtype=float);B=np.asarray(requested_responses,dtype=float);mask=np.array(protected,dtype=bool)
    # ONE factorization/shared source matrix for ALL target columns.
    try:
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            delta,_,rank,singular=np.linalg.lstsq(H,B,rcond=1e-6)
            effect=H@delta;error=np.abs(effect-B)
    except np.linalg.LinAlgError as exc:raise ValueError('Numerical factorization failed; no weight plan returned') from exc
    norms=np.array([math.hypot(*col) for col in delta.T])
    finite_float=lambda v:float(v) if math.isfinite(v) else None
    checks={'finite':bool(np.isfinite(delta).all() and np.isfinite(effect).all() and np.isfinite(norms).all()),
      'every_source_response_residual':bool(np.max(error)<=1e-6),
      'every_protected_source_response':bool(np.max(np.abs(effect[mask]))<=1e-6),
      'every_row_delta_norm':bool(np.max(norms)<=maximum_row_delta_l2)}
    passed=all(checks.values())
    return {'method':'one_shared_source_matrix_joint_F64_response_inverse_v146','status':'F64_source_checks_pass_stored_native_not_proven' if passed else 'rejected_F64_source_constraints',
      'source_checks_pass':passed,'checks':checks,'source_roles':count,'protected_roles':int(mask.sum()),'edit_roles':int((~mask).sum()),'width':width,'output_rows':row_ids,
      'factorizations':1,'rank':int(rank),'rcond':1e-6,'maximum_residual':1e-6,'maximum_row_delta_l2':maximum_row_delta_l2,
      'singular_values':[finite_float(v) for v in singular],'source_response_residual_max_abs':finite_float(np.max(error)),'protected_response_max_abs':finite_float(np.max(np.abs(effect[mask]))),
      'row_diagnostics':[{'row_id':token,'delta_l2':finite_float(norms[j]),'response_residual_max_abs':finite_float(np.max(error[:,j])),'worst_source_role':int(np.argmax(error[:,j])) if np.isfinite(error[:,j]).all() else None,
        'protected_response_max_abs':finite_float(np.max(np.abs(effect[mask,j]))),'nonzero_requested_roles':int(np.count_nonzero(B[:,j]))} for j,token in enumerate(row_ids)],
      'delta_rows_f64':[{'row_id':token,'values':delta[:,j].tolist()} for j,token in enumerate(row_ids)] if passed else None,
      'model_files_read_or_written':False,'stored_dtype_feasibility_proven':False,'native_response_proven':False,'complete_reply_correctness_proven':False,
      'scope':'Supplied source arrays only; provenance and source/evaluation permissions must be enforced by caller. All source rows/duplicates retained. One truncated minimum-norm F64 solve with fixed rcond and raw residual/norm checks; not gradient training, global feasibility proof, F16 quantization, safe cell selection, unseen-state preservation or complete-answer improvement. Rejected plans return NO weight deltas.'}


def serve():
    from typing import Any
    from pydantic import StrictBool,StrictFloat,StrictInt
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    server=FastMCP('gguf-debugger-joint-readout-response-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False))
    def model_solve_joint_readout_response(activations:list[list[StrictFloat|StrictInt]],requested_responses:list[list[StrictFloat|StrictInt]],protected:list[StrictBool],row_ids:list[StrictInt],maximum_row_delta_l2:StrictFloat|StrictInt=10.)->dict[str,Any]:
        """Derive up to64 output-row F64 deltas simultaneously from explicit SOURCE final activations and desired logit changes. 2..512roles,width<=4096,cells<=524288;strict zero response for protected roles. ONEsharedlstsq,rcond1e-6,residual<=1e-6,norm<=cap;contradictions reject and return NOdeltas. No GGUF/file/native I/O or gradient training. Requires numerics. Fixed source arithmetic only;F16/native/freeanswer/heldoutchecks still required. Not source provenance certification."""
        return solve_joint_readout_response(activations,requested_responses,protected,row_ids,maximum_row_delta_l2)
    server.run(transport='stdio')


if __name__=='__main__':serve()
