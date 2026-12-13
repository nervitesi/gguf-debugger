"""Compare two verified response recipes at one unchanged source activation.

No fitting, native execution or candidate tensors. Private verification guards
from both analyses remain live until the atomic report is published.
"""
import math
from pathlib import Path
from .ffn_identifiability import _explain_ffn_identifiability, _verify_resolutions
from .ffn_contrast import _publish
from .provenance import source_stat


def compare_ffn_responses(before_recording_file,after_recording_file,query_trace_file,
        frame_index,target_token_id,token_a,token_b,allowed,output=None,reuse_verified_receipt=True):
    if type(reuse_verified_receipt) is not bool:raise ValueError('reuse_verified_receipt must be a bool')
    if type(frame_index) is not int or not 0<=frame_index<16:raise ValueError('Use frame0..15')
    if any(type(t) is not int or t<0 for t in (target_token_id,token_a,token_b)) or token_a==token_b:
        raise ValueError('Use a target and two distinct nonnegative integer token IDs')
    if any(not isinstance(f,(str,Path)) or not str(f) for f in (before_recording_file,after_recording_file,query_trace_file)):
        raise ValueError('Provide two receipts and a source query')
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):
        raise FileExistsError('Use a new response comparison report path')
    aliases=[(str(f),str(allowed(f)),False) for f in (before_recording_file,after_recording_file,query_trace_file)]
    reports=[];guards=[];contexts=[]
    for _,path,_ in aliases[:2]:
        report,guard,context=_explain_ffn_identifiability(path,allowed,
            query_trace_file=aliases[2][1],frame_index=frame_index,target_token_id=target_token_id,
            token_a=token_a,token_b=token_b,top_k=1,reuse_verified_receipt=reuse_verified_receipt,
            include_factor_contributions=True)
        reports.append(report);guards.append(guard);contexts.append(context)
    before,after=reports
    if (before['source'],before['source_sha256'])!=(after['source'],after['source_sha256']):
        raise ValueError('Response comparison requires the same source file and SHA')
    if contexts[0]['certificate']!=contexts[1]['certificate']:
        raise ValueError('Response comparison requires identical source tensor/readout geometry')
    bindings={}
    for report in reports:
        for path,identity in report['file_bindings'].items():
            if path in bindings and bindings[path]!=identity:raise ValueError('Shared comparison input changed between proofs')
            bindings[path]=identity
    parts=[r['geometry']['query']['token_pair']['factor_contributions'] for r in reports]
    if parts[0]['source_pre_RMS_gap']!=parts[1]['source_pre_RMS_gap']:
        raise ValueError('Response comparison source activation/pair gap differs')
    entries=[{f['target_token_id']:f for f in p['factors']} for p in parts]
    definitions=[{f['target']:f for f in c['factors']} for c in contexts]
    changes=[]
    for target in sorted(set(entries[0])|set(entries[1])):
        old,new=[e.get(target) for e in entries];od,nd=[d.get(target) for d in definitions]
        both=old is not None and new is not None
        changes.append({'target_token_id':target,'presence':'both' if both else 'added' if new else 'removed',
            'before':old,'after':new,
            'fitted_boost_unchanged':old['fitted_response_boost']==new['fitted_response_boost'] if both else None,
            'direction_unchanged':od['direction']==nd['direction'] if both else None,
            'source_token_unchanged':old['source_token_id']==new['source_token_id'] if both else None,
            'response_change':new['response']-old['response'] if both else None,
            'pair_slope_change':new['readout_pair_slope']-old['readout_pair_slope'] if both else None,
            'unrounded_gap_contribution_change':(new['unrounded_pre_RMS_gap_contribution'] if new else 0.)-
                                                   (old['unrounded_pre_RMS_gap_contribution'] if old else 0.)})
    total_change=parts[1]['unrounded_total_pre_RMS_gap']-parts[0]['unrounded_total_pre_RMS_gap']
    change_sum=math.fsum(f['unrounded_gap_contribution_change'] for f in changes)
    error=abs(change_sum-total_change);scale=max(1.,abs(total_change),math.fsum(abs(f['unrounded_gap_contribution_change']) for f in changes))
    if not math.isfinite(error) or error>1e-10*scale:raise ValueError('Response comparison fails signed gap conservation')
    def final_verify():
        _verify_resolutions(aliases,{},allowed)
        for guard in guards:guard()
        _verify_resolutions(aliases,{},allowed)
        # Late stamps also catch a first-proof dependency changed while the
        # second proof's final SHA/resolution pass was in progress.
        for path,identity in bindings.items():
            if source_stat(allowed(path))!=identity['stat']:raise ValueError('Comparison dependency changed before publication')
    final_verify()
    def side(i):
        r=reports[i];g=r['geometry']
        return {k:r[k] for k in ('recording_file','receipt_sha256','candidate_sha256_from_verified_receipt','verification_cache')}|{
            'numerical_rank':g['numerical_rank'],'nullity':g['nullity'],
            'unrounded_total_pre_RMS_gap':parts[i]['unrounded_total_pre_RMS_gap'],
            'unrounded_contributions_sum':parts[i]['contributions_sum']}
    result={'schema':1,'method':'source_bound_ffn_response_comparison_v1','source':before['source'],
        'source_sha256':before['source_sha256'],'query_trace_file':aliases[2][1],'frame_index':frame_index,
        'target_token_id':target_token_id,'token_a':token_a,'token_b':token_b,'orientation':'b_minus_a',
        'source_pre_RMS_gap':parts[0]['source_pre_RMS_gap'],'before':side(0),'after':side(1),
        'columns_unchanged':contexts[0]['columns']==contexts[1]['columns'],'factors':changes,
        'unrounded_gap_change':total_change,'factor_change_sum':change_sum,'sum_reconstruction_error':error,
        'file_bindings':bindings,'both_receipts_exactly_verified':True,'query_results_cached':False,
        'stored_F32_rounding_included':False,'serialized_candidate_files_read':False,
        'individual_factor_intervention_verified':False,'native_argmax_verified':False,
        'new_weight_plan':False,'model_files_modified':False,'new_native_execution':False,'training_applied':False,
        'scope':'Same verified source activation/pair. Compares unrounded recipe effects, not physical stored-F32 changes, final RMS or native/whole-answer correctness. A fitted boost is distinct from the query response; factor labels are not semantic circuits. No evaluation fitting or independently tested factor removal. Use model_explain_ffn_logit_change for actual stored weights/native traces.'}
    if any(r.get('compiled_certificate_verified') for r in reports):
        result['both_receipts_exactly_verified']=all(r['exact_receipt_recomputation_verified'] for r in reports)
        result['both_receipts_verified']=True
        result['receipt_verification_kinds']=[r.get('receipt_verification_kind','exact_legacy_receipt_recomputation') for r in reports]
        for i,name in enumerate(('before','after')):
            if reports[i].get('compiled_certificate_verified'):
                result[name]['compiled_verification']=reports[i]['compiled_verification']
        for row in changes:
            for i,name in enumerate(('before','after')):
                definition=definitions[i].get(row['target_token_id'])
                row[name+'_direction_L2']=math.sqrt(math.fsum(v*v for v in definition['direction'])) if definition else None
    if output is not None:
        result['comparison_report_file']=str(Path(output).absolute());_publish(output,result,final_verify)
    return result
