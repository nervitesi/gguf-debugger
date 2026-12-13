"""Isolated readout attribution profile for native chunked-prefill captures.

Exact original attribution body, root checks, model isolation and numerical
gates. Only replace the old snapshot-count gate with explicit native batch
boundary matching. Original modules/globals/strict profile stay unchanged.
"""
import inspect,types
from . import output_inverse as inverse
from . import f16_readout_attribution as original


def _allow_prefill_states(states,rows,run):
    count=run.get('prompt_token_count')
    if type(count) is not int or not 1<=count<=65536 or count!=len(run.get('prompt_token_ids',[])):
        raise ValueError('Bounded exact native prompt count required')
    needed={(r['phase'],r['input_position']) for r in rows}
    if not needed<=set(states):raise ValueError('Complete final activation required for every logits row')
    extra=set(states)-needed
    if extra:
        batch=run.get('batch_size')
        if type(batch) is not int or not 1<=batch<=65536:raise ValueError('Native batch size required for intermediate prefill states')
        if any(phase!='prefill' or not 0<=position<count-1 or (position+1)%batch for phase,position in extra):
            raise ValueError('Extra norm states must be exact intermediate native prefill batch boundaries')


_source=inspect.getsource(inverse._snapshot)
_needle="    if len(states) != len(rows):\n        raise ValueError('Exactly one complete final activation required')"
if _source.count(_needle)!=1:raise RuntimeError('Unexpected frozen snapshot source; cannot apply bounded prefill profile')
_snapshot_globals={**vars(inverse),'_allow_prefill_states':_allow_prefill_states}
exec(compile(_source.replace(_needle,'    _allow_prefill_states(states, rows, run)'),'<private-bounded-prefill-snapshot>','exec'),_snapshot_globals)
_private_globals={**vars(original),'_snapshot':_snapshot_globals['_snapshot']}


def _clone(fn):
    copy=types.FunctionType(fn.__code__,_private_globals,fn.__name__,fn.__defaults__,fn.__closure__)
    copy.__kwdefaults__=fn.__kwdefaults__;copy.__annotations__=fn.__annotations__;return copy


_private_globals['_snapshot_checked']=_clone(original._snapshot_checked)


def _publish_profile(path,result,verify):
    result['snapshot_profile']='native_prefill_batch_boundaries_v1'
    return original._publish(path,result,verify)


_private_globals['_publish']=_publish_profile
_private_explain=_clone(original.explain_f16_output_row_change)


def explain_f16_output_row_change(before_trace_file,after_trace_file,frame_index,row_id,contrast_token_id,allowed,top_k=24,output=None,pre_publish=None):
    result=_private_explain(before_trace_file,after_trace_file,frame_index,row_id,contrast_token_id,allowed,top_k=top_k,output=output,pre_publish=pre_publish)
    return {**result,'snapshot_profile':'native_prefill_batch_boundaries_v1'}


_private_globals['explain_f16_output_row_change']=explain_f16_output_row_change
serve=_clone(original.serve)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);args=parser.parse_args();serve(args.root,args.work)
