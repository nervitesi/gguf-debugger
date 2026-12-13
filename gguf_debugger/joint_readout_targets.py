"""Compile desired source token IDs into a jointly checked F64 readout plan."""
import math
from .joint_readout_response import solve_joint_readout_response


def _real(value,bound):
    return type(value) in (int,float) and abs(value)<=bound and math.isfinite(value)


def plan_joint_readout_targets(activations,desired_token_ids,row_ids,selected_scores,unselected_max_scores,desired_margin=1.1,maximum_row_delta_l2=10.):
    if not isinstance(activations,list) or not 2<=len(activations)<=512 or not isinstance(activations[0],list):raise ValueError('Require2..512 source activations')
    count=len(activations);width=len(activations[0])
    if not 1<=width<=4096 or count*width>524288 or any(not isinstance(row,list) or len(row)!=width or any(not _real(v,1e12) for v in row) for row in activations):
        raise ValueError('Bounded rectangular finite source H required')
    if not isinstance(row_ids,list) or not 1<=len(row_ids)<=64 or any(type(v) is not int or not 0<=v<262144 for v in row_ids) or any(a>=b for a,b in zip(row_ids,row_ids[1:])):raise ValueError('Require sorted unique bounded output token IDs')
    if not isinstance(desired_token_ids,list) or len(desired_token_ids)!=count or any(type(v) is not int or v< -1 or v>=262144 for v in desired_token_ids):
        raise ValueError('One exact desired token ID or protected label-1 per source row')
    targets=set(desired_token_ids)-{-1}
    if -1 not in desired_token_ids or targets!=set(row_ids):raise ValueError('At least one protected role and every declared target token exactly covered required')
    if not isinstance(selected_scores,list) or len(selected_scores)!=count or any(not isinstance(row,list) or len(row)!=len(row_ids) or any(not _real(v,1e6) for v in row) for row in selected_scores):
        raise ValueError('Finite selected score matrix aligned with source rows/token IDs required')
    if not isinstance(unselected_max_scores,list) or len(unselected_max_scores)!=count or any(not _real(v,1e6) for v in unselected_max_scores):raise ValueError('One finite maximum over ALL unselected vocabulary rows per source required')
    if not _real(desired_margin,1e6) or desired_margin<=0:raise ValueError('Positive finite desired margin<=1e6 required')
    indices={token:j for j,token in enumerate(row_ids)};B=[[0.]*len(row_ids) for _ in activations];before=[]
    for i,target in enumerate(desired_token_ids):
        if target==-1:continue
        j=indices[target];other=max([unselected_max_scores[i]]+[v for k,v in enumerate(selected_scores[i]) if k!=j])
        gap=selected_scores[i][j]-other;B[i][j]=max(0.,desired_margin-gap);before.append((i,target,gap))
    plan=solve_joint_readout_response(activations,B,[v==-1 for v in desired_token_ids],row_ids,maximum_row_delta_l2)
    linear_pass=plan['source_checks_pass'];margins=[]
    if linear_pass:
        import numpy as np
        delta=np.array([r['values'] for r in plan['delta_rows_f64']]).T
        new=np.array(selected_scores)+np.array(activations)@delta
        for i,target,gap in before:
            j=indices[target];other=max([unselected_max_scores[i]]+[float(v) for k,v in enumerate(new[i]) if k!=j])
            margins.append({'source_role':i,'target_token_id':target,'before':gap,'after':float(new[i,j])-other})
    minimum=min((m['after'] for m in margins),default=None)
    checks={**plan['checks'],'all_joint_target_margins':bool(minimum is not None and minimum>=desired_margin-1e-6),
      'all_joint_target_strict_winners':bool(minimum is not None and minimum>0)}
    passed=all(checks.values())
    return {**plan,'method':'desired_SOURCE_token_to_joint_F64_readout_plan_v147','linear_solver_method':plan['method'],
      'status':'F64_target_checks_pass_stored_native_not_proven' if passed else 'rejected_F64_target_constraints',
      'source_checks_pass':passed,'linear_source_checks_pass':linear_pass,'checks':checks,
      'desired_margin':desired_margin,'desired_token_ids':desired_token_ids,'requested_responses':B,'joint_target_margins':margins,
      'minimum_joint_target_margin':minimum,'delta_rows_f64':plan['delta_rows_f64'] if passed else None,
      'supplied_scores_proven_from_model':False,'unselected_vocabulary_maximum_proven':False,'tokenization_proven':False,
      'scope':'Explicit SOURCE activations, desired token labels and supplied original selected scores+maximum over ALL unselected vocabulary rows. Compile zero shifts on all protected/other-target roles and raise matching targets only, then ONE shared F64 inverse and check joint margins/strict winners. Caller must certify source permissions, exact tokenization and score provenance. No prompt parsing, answer correctness, quantization, native inference, model export or unseen-state guarantee. Failure returns NO deltas.'}


def serve():
    from typing import Any
    from pydantic import StrictFloat,StrictInt
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    server=FastMCP('gguf-debugger-joint-readout-targets-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False))
    def model_plan_joint_readout_targets(activations:list[list[StrictFloat|StrictInt]],desired_token_ids:list[StrictInt],row_ids:list[StrictInt],selected_scores:list[list[StrictFloat|StrictInt]],unselected_max_scores:list[StrictFloat|StrictInt],desired_margin:StrictFloat|StrictInt=1.1,maximum_row_delta_l2:StrictFloat|StrictInt=10.)->dict[str,Any]:
        """Compile desired SOURCE tokens to F64 readout deltas in ONE joint solve. Label-1 protects a source role. Supply original scores for1..64selectedrows and maximum over ALL remaining vocabulary at EVERYsource. Reports compiled shifts/joint margins/strict winners;rejects incompatible/norm/marginfailures WITHOUTweights. H2..512rows,width4096,cells524288. Caller certifies native tokenization/provenance. No GGUF/files/native/gradienttraining;F16/freeanswer/heldoutgates still required."""
        return plan_joint_readout_targets(activations,desired_token_ids,row_ids,selected_scores,unselected_max_scores,desired_margin,maximum_row_delta_l2)
    server.run(transport='stdio')


if __name__=='__main__':serve()
