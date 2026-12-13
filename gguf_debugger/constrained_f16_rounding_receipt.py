"""Preferred receipt profile; original frozen numerical/MCP profile unchanged.

SciPy1.18 pops disp/node_limit from the supplied options dict. Recover the
requested values from the original function's literal, without another solve.
"""
import ast,inspect,types
from . import constrained_f16_rounding as original


def requested_options():
    tree=ast.parse(inspect.getsource(original.plan_rounding))
    values=[ast.literal_eval(node.value) for node in ast.walk(tree) if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='options' for t in node.targets)]
    expected={'time_limit':30.,'node_limit':2000,'mip_rel_gap':0.,'presolve':True,'disp':False}
    if values!=[expected]:raise RuntimeError('Unexpected frozen rounding options literal')
    return expected


def recover_options(report):
    expected=requested_options();received=dict(report['options'])
    if received not in (expected,{k:v for k,v in expected.items() if k not in ('disp','node_limit')}):
        raise ValueError('Unexpected SciPy options mutation; cannot certify receipt')
    return {**report,'options':expected,'options_serialized_by_original_profile':received,
            'receipt_profile':'original_literal_with_SciPy_pop_recovery_v141','numerical_method_changed':False}


def plan_rounding(activations,original_row,ideal_row,protected,base_margin,native_target,native_best_other,native_winner,row_id):
    return recover_options(original.plan_rounding(activations,original_row,ideal_row,protected,base_margin,native_target,native_best_other,native_winner,row_id))


serve=types.FunctionType(original.serve.__code__,{**vars(original),'plan_rounding':plan_rounding},original.serve.__name__,original.serve.__defaults__,original.serve.__closure__)


if __name__=='__main__':serve()
