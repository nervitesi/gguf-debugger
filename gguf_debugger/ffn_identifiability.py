"""Source-bound identifiability certificate for one verified F32 response factor.

Recompute an EXISTING receipt or revalidate its bounded process-local proof. No new plan/model/native execution.
Hypothetical bounds describe unrounded linear responses, not safe GGUF edits.
"""
import hashlib
import json
import math
from pathlib import Path
from collections import OrderedDict
import threading
import struct

from . import float_ffn as _float_module
from .float_ffn import METHOD,_derive,_layout
from .half_ffn import _recording,_trajectory,_batches
from .ffn_contrast import _bindings,_verify,_publish
from .provenance import source_stat
from .response_identifiability import _numpy,response_identifiability
from . import compiled_ffn_proof as _compiled


# Private, immutable, process-local proof data. Query conclusions are never cached.
_CACHE_MAX_ENTRIES=8
_CACHE_MAX_BYTES=8*1024**2
_CACHE_MAX_ENTRY_BYTES=2*1024**2
_VERIFIED_PROOFS=OrderedDict()
_PROOF_LOCK=threading.Lock()
_PROOF_BYTES=0


def _clear_verified_proofs():
    global _PROOF_BYTES
    with _PROOF_LOCK:_VERIFIED_PROOFS.clear();_PROOF_BYTES=0


def _proof_cache_info():
    with _PROOF_LOCK:return {'entries':len(_VERIFIED_PROOFS),'payload_bytes':_PROOF_BYTES,'max_entries':_CACHE_MAX_ENTRIES,'max_payload_bytes':_CACHE_MAX_BYTES,'max_entry_payload_bytes':_CACHE_MAX_ENTRY_BYTES}


def _proof_key(path,digest):
    # Retain callable references, not reusable object IDs. A changed verifier is a miss.
    return (str(path),digest,_derive,_layout,_recording,_trajectory,_float_module._trajectory,
            _float_module._batches,_float_module.solve_metric_response,_float_module.solve_equalities,_float_module.preview_mixed_ffn,
            _compiled._source_points,_compiled._trajectory)


def _proof_get(key):
    with _PROOF_LOCK:
        value=_VERIFIED_PROOFS.get(key)
        if value is not None:_VERIFIED_PROOFS.move_to_end(key)
        return value


def _proof_remove(key):
    global _PROOF_BYTES
    with _PROOF_LOCK:
        previous=_VERIFIED_PROOFS.pop(key,None)
        if previous is not None:_PROOF_BYTES-=len(previous)


def _proof_put(key,value):
    global _PROOF_BYTES
    if len(value)>min(_CACHE_MAX_ENTRY_BYTES,_CACHE_MAX_BYTES):return False
    with _PROOF_LOCK:
        previous=_VERIFIED_PROOFS.pop(key,None)
        if previous is not None:_PROOF_BYTES-=len(previous)
        while _VERIFIED_PROOFS and (len(_VERIFIED_PROOFS)>=_CACHE_MAX_ENTRIES or _PROOF_BYTES+len(value)>_CACHE_MAX_BYTES):
            _,discarded=_VERIFIED_PROOFS.popitem(last=False);_PROOF_BYTES-=len(discarded)
        if _CACHE_MAX_ENTRIES<1:return False
        _VERIFIED_PROOFS[key]=value;_PROOF_BYTES+=len(value)
    return True


def _record_resolutions(rec):
    result=[(str(rec['path']),str(rec['path']),False),(rec['run']['source_files'][0]['path'],str(rec['model']),False)]
    for suffix,resolved in zip(('.data.bin','.logits.bin'),rec['files'][1:]):result.append((str(rec['path'])+suffix,str(resolved),True))
    return result


def _verify_resolutions(resolutions,sizes,allowed):
    # Recheck original indirections as well as canonical files; no alias/root bypass.
    for alias,resolved,forbid_symlink in resolutions:
        if forbid_symlink and Path(alias).is_symlink():raise ValueError('Verified proof sidecar became a symlink')
        if str(allowed(alias))!=resolved:raise ValueError('Verified proof dependency resolution changed')
    for f,size in sizes.items():
        if allowed(f).stat().st_size!=size:raise ValueError('Verified proof input size changed')


def _verify_dependencies(bindings,resolutions,sizes,allowed):
    _verify_resolutions(resolutions,sizes,allowed);_verify(bindings,allowed)


def _reuse_parent_proof(path,identity,source,certificate,allowed):
    # Only the SAME verifier that created legacy proofs may vouch for a
    # compiled parent's exact recomputation. Missing/changed verifier is a
    # cache miss, never a reason to relax the normal cold verification.
    if _float_module._derive is not _derive:return None
    key=_proof_key(path,identity['sha256']);cached=_proof_get(key)
    if cached is None:return None
    data=json.loads(cached)
    try:
        _verify_dependencies(data['bindings'],data['resolutions'],data['sizes'],allowed)
        if ('compiled_verification' in data or data['bindings'].get(str(path))!=identity or
            data['source']!=str(source) or data['certificate']!=certificate):
            raise ValueError('Verified parent proof context differs')
    except (OSError,ValueError):_proof_remove(key);raise
    # Pass every dependency/indirection on to the child's final publication
    # guard, not just a boolean claiming that an earlier proof succeeded.
    return {k:data[k] for k in ('bindings','resolutions','sizes')}


def _store_recomputed_parent(data,source,certificate,norm,vectors,calibration,tokenizer,records,bindings,sizes):
    # A compiled-first workflow must also save the parent it just proved.
    # Store ONLY parent/source/recording dependencies, never child JSON or
    # direction-plan dependencies in an otherwise independent legacy proof.
    if not data['parent_recomputed'] or _float_module._derive is not _derive:return False
    path=data['parent_path'];identity=data['parent_identity'];key=_proof_key(path,identity['sha256'])
    if _proof_get(key) is not None:return False
    files={path,str(source),*(str(f) for rec in records for f in rec['files'])}
    parent_bindings={f:bindings[f] for f in sorted(files)}
    if parent_bindings[path]!=identity:raise ValueError('Recomputed parent identity changed')
    resolutions=list(dict.fromkeys(tuple(r) for rec in records for r in _record_resolutions(rec)))
    packed=json.dumps({'source':str(source),'certificate':certificate,'norm':norm.tolist(),'vectors':vectors,
        'calibration':calibration,'tokenizer':tokenizer,'bindings':parent_bindings,'resolutions':resolutions,
        'sizes':{f:sizes[f] for f in parent_bindings}},
        sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    return _proof_put(key,packed)


def _explain_ffn_identifiability(recording_file,allowed,query_trace_file=None,frame_index=0,target_token_id=None,
        relative_slack=.05,top_k=16,weight_row=None,token_a=None,token_b=None,output=None,reuse_verified_receipt=True,include_factor_contributions=False):
    if type(reuse_verified_receipt) is not bool:raise ValueError('reuse_verified_receipt must be a bool')
    if type(include_factor_contributions) is not bool:raise ValueError('include_factor_contributions must be a bool')
    if include_factor_contributions and (query_trace_file is None or token_a is None or token_b is None):raise ValueError('Factor contributions require a source query and token pair')
    if (type(frame_index) is not int or not 0<=frame_index<16 or type(top_k) is not int or not 1<=top_k<=64 or
        type(relative_slack) not in (int,float) or not math.isfinite(relative_slack) or not 0<=relative_slack<=1):raise ValueError('Use frame0..15,top_k1..64,relative_slack0..1')
    for value in (target_token_id,weight_row,token_a,token_b):
        if value is not None and (type(value) is not int or value<0):raise ValueError('Use nonnegative integer indices')
    if (token_a is None)!=(token_b is None) or (token_a is not None and (query_trace_file is None or token_a==token_b)):raise ValueError('Provide two distinct query token IDs together')
    if query_trace_file is None and frame_index!=0:raise ValueError('frame_index requires a source query trace')
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):raise FileExistsError('Use a new identifiability report path')
    np=_numpy();path=allowed(recording_file)
    if path.stat().st_size>4*1024**2:raise ValueError('F32 receipt exceeds4MiB')
    stamp=source_stat(path);blob=path.read_bytes();a=json.loads(blob)
    compiled=a.get('method') in _compiled.METHODS
    if type(a.get('schema')) is not int or a['schema']!=1 or (a.get('method')!=METHOD and not compiled) or not isinstance(a.get('inputs'),dict):raise ValueError('Expected source-bound F32 receipt')
    inputs=a['inputs'];keys={'cases','calibration_trace_files','columns','calibration_strength','score_gap','max_delta_l2','max_trace_count','max_columns','direction_mode','max_hard_points','max_source_logits','retained_responses'}
    cases=inputs.get('cases');calibration=inputs.get('calibration_trace_files');capacity=inputs.get('max_trace_count',16);hard_capacity=inputs.get('max_hard_points',96);logit_capacity=inputs.get('max_source_logits',16_000_000)
    if (set(inputs)-keys or type(capacity) is not int or capacity not in (16,18,20,21,24) or type(hard_capacity) is not int or hard_capacity not in (96,128) or
        type(logit_capacity) is not int or logit_capacity not in (16_000_000,20_000_000,24_000_000) or not isinstance(cases,list) or not 1<=len(cases)<=capacity or
        any(not isinstance(c,dict) or not isinstance(c.get('trace_file'),str) for c in cases) or not isinstance(calibration,list) or len(calibration)>16 or any(not isinstance(f,str) for f in calibration)):
        raise ValueError('Use bounded existing F32 receipt inputs')
    digest=hashlib.sha256(blob).hexdigest();key=_proof_key(path,digest)
    if compiled:key+=(_compiled.cache_token(),_reuse_parent_proof)
    cached=_proof_get(key) if reuse_verified_receipt else None
    cache_hit=cached is not None;cache_stored=False
    compiled_data=None;compiled_verification=None
    if cache_hit:
        data=json.loads(cached);fit_bindings=data['bindings'];resolutions=data['resolutions'];sizes=data['sizes']
        try:_verify_dependencies(fit_bindings,resolutions,sizes,allowed)
        except (OSError,ValueError):_proof_remove(key);raise
        if fit_bindings[str(path)]['stat']!=stamp or fit_bindings[str(path)]['sha256']!=digest:raise ValueError('Receipt changed during cache lookup')
        source=allowed(data['source']);cert=data['certificate'];norm=np.asarray(data['norm'],dtype=float)
        vectors=data['vectors'];cal=data['calibration'];tokenizer=data['tokenizer']
        if compiled:compiled_verification=data['compiled_verification']
    else:
        first=_recording(cases[0]['trace_file'],allowed);source=first['model'];cert,norm=_layout(source,np)
        records=[];points=0
        for i,c in enumerate(cases):
            rec=first if i==0 else _recording(c['trace_file'],allowed);points+=len(rec['frames'])
            if rec['model']!=source or points>hard_capacity or (points+len(calibration))*cert['vocab']>logit_capacity:raise ValueError('Mixed source or F32 receipt point/logit budget exceeded')
            records.append(rec)
        for f in calibration:
            rec=_recording(f,allowed)
            if rec['model']!=source or len(rec['frames'])!=1:raise ValueError('Use same-source prefill calibration')
            records.append(rec)
        files=[path,source,*[f for rec in records for f in rec['files']]];fit_bindings=_bindings(files)
        if fit_bindings[str(path)]['stat']!=stamp or fit_bindings[str(path)]['sha256']!=digest:raise ValueError('Receipt changed during binding')
        resolutions=[item for rec in records for item in _record_resolutions(rec)]
        if compiled:
            compiled_data=_compiled.verify_compiled_receipt(a,allowed,source,cert,norm,np,
                parent_proof_lookup=_reuse_parent_proof if reuse_verified_receipt else None)
            for f,identity in compiled_data['bindings'].items():
                if f in fit_bindings and fit_bindings[f]!=identity:raise ValueError('Compiled proof shared dependency changed')
                fit_bindings[f]=identity
            resolutions=list(dict.fromkeys(tuple(r) for r in resolutions+compiled_data['resolutions']))
            compiled_verification=compiled_data['verification']
        else:
            expected=_derive(**inputs,allowed=allowed)
            if expected!=a:raise ValueError('F32 receipt differs from recomputed source/snapshots/coefficients')
        sizes={f:allowed(f).stat().st_size for f in fit_bindings}
    if weight_row is not None and weight_row>=cert['width']:raise ValueError('Weight row outside source down tensor')
    if token_a is not None and max(token_a,token_b)>=cert['vocab']:raise ValueError('Query token outside source vocabulary')
    factors=a['factors']
    if target_token_id is None:
        if len(factors)!=1:raise ValueError('Select target_token_id for a multi-factor receipt')
        factor=factors[0]
    else:
        selected=[f for f in factors if f['target']==target_token_id]
        if len(selected)!=1:raise ValueError('Target factor absent or ambiguous')
        factor=selected[0]
    cols=a['columns']
    if not cache_hit:
        if compiled:
            vectors=compiled_data['vectors'];cal=compiled_data['calibration'];tokenizer=compiled_data['tokenizer']
        else:
            vectors=[];cal=[];tokenizer=None
            for entries,destination,is_cal in [(cases,vectors,False),([{'trace_file':f,'role':'preserve'} for f in calibration],cal,True)]:
                for c in entries:
                    case={k:v for k,v in c.items() if k in ('trace_file','role','target_token_ids')}
                    found,_,_,tok=_trajectory(case,source,cert,norm,allowed,np)
                    if tokenizer is not None and tokenizer!=tok:raise ValueError('Mixed source tokenizers')
                    tokenizer=tok
                    for point in found:
                        if not is_cal:
                            check=a['checks'][len(vectors)]
                            if (point['trace'],point['frame'])!=(check['trace'],check['frame']):raise ValueError('Receipt point order differs')
                        destination.append(point['x'][cols].tolist())
        _verify_dependencies(fit_bindings,resolutions,sizes,allowed)
        if reuse_verified_receipt:
            if compiled:_store_recomputed_parent(compiled_data,source,cert,norm,vectors,cal,tokenizer,records,fit_bindings,sizes)
            packed_data={'source':str(source),'certificate':cert,'norm':norm.tolist(),'vectors':vectors,'calibration':cal,'tokenizer':tokenizer,
                'bindings':fit_bindings,'resolutions':resolutions,'sizes':sizes}
            if compiled:packed_data['compiled_verification']=compiled_verification
            packed=json.dumps(packed_data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
            cache_stored=_proof_put(key,packed)
    bindings=dict(fit_bindings)
    query_rec=_recording(query_trace_file,allowed) if query_trace_file is not None else None
    if query_rec is not None:
        if query_rec['model']!=source or frame_index>=len(query_rec['frames']):raise ValueError('Query must bind the same source and an existing frame')
        for f,identity in _bindings(query_rec['files']).items():
            if f in bindings and bindings[f]!=identity:raise ValueError('Shared query/fit input changed')
            bindings[f]=identity
    query=None;query_point=None;query_provenance=None
    if query_rec is not None:
        found,query_provenance,_,tok=_trajectory({'trace_file':str(query_rec['path']),'role':'preserve'},source,cert,norm,allowed,np)
        if tok!=tokenizer:raise ValueError('Query tokenizer differs')
        query_point=found[frame_index];query=query_point['x'][cols].tolist()
        # All query frames are finite/graph-checked; arithmetic gate is selected-frame only.
        for tensor,vector,reference in [(cert['down'],query_point['x'],query_point['down']),(cert['readout'],query_point['h'],query_point['logits'])]:
            rows=list(_batches(source,tensor,[vector]))
            if len(rows)!=1 or float(np.max(np.abs(np.asarray(rows[0][1][0])-reference)))>.001:raise ValueError('Selected query source reconstruction exceeds .001')
    b=[factor['boost'] if check['target']==factor['target'] else 0. for check in a['checks']]
    geometry=response_identifiability(vectors,b,factor['solution'],cal,inputs['calibration_strength'],relative_slack,query,top_k,**({'max_constraints':hard_capacity} if hard_capacity!=96 else {}))
    for entry in geometry['top_coordinates']:entry['column']=cols[entry['index']]
    if weight_row is not None:
        down=cert['down'];size=2 if down['type']=='F16' else 4
        with source.open('rb') as f:f.seek(down['file_offset']+weight_row*cert['hidden']*size);original=np.frombuffer(f.read(cert['hidden']*size),dtype='<f2' if size==2 else '<f4').astype(float)
        cells=[];d=factor['direction'][weight_row]
        for entry in geometry['top_coordinates']:
            j=entry['index'];col=entry['column'];base=float(original[col])+math.fsum(f['direction'][weight_row]*f['solution'][j] for f in factors if f is not factor)
            endpoints=sorted(base+d*v for v in entry['interval']);planned=float(original[col])+math.fsum(f['direction'][weight_row]*f['solution'][j] for f in factors)
            cells.append({'row':weight_row,'column':col,'source_weight':float(original[col]),'planned_F32_weight':struct.unpack('<f',struct.pack('<f',planned))[0],
                'unrounded_weight_interval':endpoints,'source_byte_offset':down['file_offset']+(weight_row*cert['hidden']+col)*size})
        geometry['weight_cells']={'row':weight_row,'selected_factor_direction':d,'cells':cells,'scope':'Individual unrounded endpoints; not jointly attainable or validated serialized/native weight replacements.'}
    if query_point is not None and token_a is not None:
        rt=cert['readout'];size=2 if rt['type']=='F16' else 4;head=[]
        with source.open('rb') as f:
            for token in (token_a,token_b):
                f.seek(rt['file_offset']+token*cert['width']*size);head.append(np.frombuffer(f.read(cert['width']*size),dtype='<f2' if size==2 else '<f4').astype(float))
        contrast=(head[1]-head[0])*norm;q=np.asarray(query);base=float(contrast@query_point['y'])
        base+=math.fsum(float(contrast@np.asarray(f['direction']))*float(q@np.asarray(f['solution'])) for f in factors if f is not factor)
        slope=float(contrast@np.asarray(factor['direction']));interval=sorted(base+slope*v for v in geometry['query']['interval'])
        geometry['query']['token_pair']={'token_a':token_a,'token_b':token_b,'orientation':'b_minus_a','selected_response_slope':slope,
            'unrounded_pre_RMS_gap_at_recorded_response':base+slope*geometry['query']['recorded_response'],'unrounded_pre_RMS_gap_interval':interval,
            'both_pair_orders_possible_in_numerical_linear_budget':interval[0]<0<interval[1],
            'scope':'Fixed source activation and all other factors fixed. No final RMS/native argmax or whole-answer guarantee.'}
        if include_factor_contributions:
            entries=[]
            for index,f in enumerate(factors):
                selected=f is factor
                response=geometry['query']['recorded_response'] if selected else float(q@np.asarray(f['solution']))
                component_slope=slope if selected else float(contrast@np.asarray(f['direction']))
                entries.append({'factor_index':index,'target_token_id':f['target'],'source_token_id':f.get('source_token_id'),
                    'selected':selected,'fitted_response_boost':float(f['boost']),'response':response,'readout_pair_slope':component_slope,
                    'unrounded_pre_RMS_gap_contribution':response*component_slope})
            source_gap=float(contrast@query_point['y']);contribution_sum=math.fsum(v['unrounded_pre_RMS_gap_contribution'] for v in entries)
            canonical=geometry['query']['token_pair']['unrounded_pre_RMS_gap_at_recorded_response']
            error=abs(source_gap+contribution_sum-canonical)
            scale=max(1.,abs(source_gap),math.fsum(abs(v['unrounded_pre_RMS_gap_contribution']) for v in entries))
            if not math.isfinite(error) or error>1e-10*scale:raise ValueError('Unrounded factor contributions fail gap conservation')
            geometry['query']['token_pair']['factor_contributions']={'orientation':'b_minus_a','source_pre_RMS_gap':source_gap,
                'factors':entries,'contributions_sum':contribution_sum,'unrounded_total_pre_RMS_gap':canonical,
                'sum_reconstruction_error':error,'stored_F32_rounding_included':False,'individual_factor_intervention_verified':False,
                'scope':'Unrounded receipt components at the fixed source activation. Stored-F32 rounding, final RMS and native token choices are not decomposed. No independent factor intervention verified.'}
    final_resolutions=resolutions+(_record_resolutions(query_rec) if query_rec is not None else [])
    if compiled:
        final_resolutions=final_resolutions+[(str(recording_file),str(path),False)]
        if query_rec is not None:final_resolutions.append((str(query_trace_file),str(query_rec['path']),False))
    def final_verify():
        _verify_resolutions(final_resolutions,sizes,allowed);_verify(bindings,allowed)
    final_verify()
    result={'schema':1,'method':'source_bound_ffn_identifiability_v1','source':str(source),'source_sha256':a['source_sha256'],
        'recording_file':str(path),'receipt_sha256':bindings[str(path)]['sha256'],'candidate_sha256_from_verified_receipt':a['candidate_sha256'],
        'target_token_id':factor['target'],'other_factors_held_fixed':len(factors)-1,'geometry':geometry,'query_provenance':query_provenance,
        'file_bindings':bindings,'receipt_recomputed_exactly':not cache_hit,'exact_receipt_recomputation_verified':True,
        'verification_cache':{'enabled':reuse_verified_receipt,'hit':cache_hit,'stored_this_call':cache_stored,'fresh_dependency_SHA_stat_and_resolution_checks':True,
            'query_results_cached':False,**_proof_cache_info()},'selected_query_frame':frame_index if query_rec else None,
        'new_weight_plan':False,'model_files_modified':False,'new_native_execution':False,'training_applied':False,
        'stored_F32_alternatives_verified':False,'full_answer_correctness_verified':False,
        'scope':'Existing receipt verification and numerical unrounded response bounds only. No fitted query/evaluation state, weight/model write or new inference.'}
    if compiled:
        result.update(receipt_recomputed_exactly=False,exact_receipt_recomputation_verified=False,
            compiled_certificate_verified=True,compiled_verification=compiled_verification,
            compiled_proof_recomputed_this_call=not cache_hit,
            receipt_verification_kind='source_whole_vocabulary_KKT_and_stored_F32_hash',
            compiled_alternative_scope='Identifiability intervals vary U with D held fixed. Only recorded U/D have the compiled optimum and stored-F32 proof; hypothetical endpoints are not reverified compiled plans.')
    if output is not None:
        result['identifiability_report_file']=str(Path(output).absolute());_publish(output,result,final_verify)
    return result,final_verify,{'certificate':cert,'columns':cols,'factors':factors}


def explain_ffn_identifiability(recording_file,allowed,query_trace_file=None,frame_index=0,target_token_id=None,
        relative_slack=.05,top_k=16,weight_row=None,token_a=None,token_b=None,output=None,reuse_verified_receipt=True,include_factor_contributions=False):
    # Keep the public report/API unchanged. Composite readers retain private
    # verification closures so both snapshots can be rechecked at publication.
    result,_,_=_explain_ffn_identifiability(recording_file,allowed,query_trace_file=query_trace_file,
        frame_index=frame_index,target_token_id=target_token_id,relative_slack=relative_slack,
        top_k=top_k,weight_row=weight_row,token_a=token_a,token_b=token_b,output=output,
        reuse_verified_receipt=reuse_verified_receipt,include_factor_contributions=include_factor_contributions)
    return result
