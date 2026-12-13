"""Isolated stricter stored-drift profile; frozen original numerical code intact."""
import inspect
from . import constrained_f16_rounding as original
from .constrained_f16_rounding_receipt import recover_options

STORED_DRIFT_CAP=.00099
NATIVE_DRIFT_CAP=.001
_source=inspect.getsource(original.plan_rounding)
_replacements={
    'lower=np.where(mask,-.001,1.-margin);upper=np.where(mask,.001,np.inf)':
    'lower=np.where(mask,-_STORED_CAP,1.-margin);upper=np.where(mask,_STORED_CAP,np.inf)',
    "'protected_drift':bool(np.max(abs(effect[mask]))<=.001)":
    "'protected_drift':bool(np.max(abs(effect[mask]))<=_STORED_CAP)"}
for old,new in _replacements.items():
    if _source.count(old)!=1:raise RuntimeError('Unexpected frozen rounding source; cannot apply stored drift guard')
    _source=_source.replace(old,new)
_private={**vars(original),'_STORED_CAP':STORED_DRIFT_CAP}
exec(compile(_source,'<private-stored-drift-guard>','exec'),_private)


def plan_rounding(activations,original_row,ideal_row,protected,base_margin,native_target,native_best_other,native_winner,row_id):
    r=recover_options(_private['plan_rounding'](activations,original_row,ideal_row,protected,base_margin,native_target,native_best_other,native_winner,row_id))
    return {**r,'method':'guarded_binary_F16_bracketing_v151','stored_protected_drift_cap':STORED_DRIFT_CAP,'mandatory_native_drift_cap':NATIVE_DRIFT_CAP,
      'numerical_method_changed':True,'profile_change':'ONLY stored protected drift cap .001 to .00099; original module unchanged, all other numerical limits/options/checks same.',
      'guard_scope':'Reserve1e-5 between stored-effect cap and mandatory actual native F32 drift cap. Engineering guard, NOT a proven floating-point error bound; actual native validation still required.'}


def serve():
    from typing import Any
    from pydantic import StrictBool,StrictFloat,StrictInt
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    server=FastMCP('gguf-debugger-guarded-F16-rounding-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_plan_guarded_f16_rounding(activations:list[list[StrictFloat|StrictInt]],original_row:list[StrictFloat|StrictInt],ideal_row:list[StrictFloat|StrictInt],protected:list[StrictBool],base_margin:list[StrictFloat|StrictInt],native_target:list[StrictFloat|StrictInt],native_best_other:list[StrictFloat|StrictInt],native_winner:list[StrictInt],row_id:StrictInt)->dict[str,Any]:
        """ONE floor/ceil binary F16 plan,30s/2000nodes,norm<=10,targetmargin>=1,protected STOREDdrift<=.00099. Stricter1e-5guard does NOTprove actualnativeF32drift<=.001;nativegate remains mandatory. SuppliedSOURCEarrays<=512rows,width4096,cells524288. Rejectwithoutstoredvaluesifrawchecks fail. No fit/model/native I/O/globaloptimalityproof. Frozenoriginalprofileunchanged."""
        return plan_rounding(activations,original_row,ideal_row,protected,base_margin,native_target,native_best_other,native_winner,row_id)
    server.run(transport='stdio')


if __name__=='__main__':serve()
