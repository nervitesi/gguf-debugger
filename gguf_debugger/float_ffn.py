"""Source-bound F32 last-FFN receipts with per-frame preservation/repair roles.

Source down weights are F16 or F32; only this tensor is written as F32. All source/graph,
full-vocabulary and actual serialized-coefficient checks precede publication.
Export recomputes the entire receipt, not just a caller-supplied factor patch.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

from .half_ffn import _recording,_trajectory,_batches
from .fp_dense import geometry
from .last_ffn import sha
from .metric_response import solve_metric_response
from .mixed_ffn import preview_mixed_ffn,export_mixed_ffn_values
from .output_inverse import solve_equalities
from .response_interval import solve_response_interval
from .provenance import source_stat
from .reader import GGUF

METHOD='sparse_float_ffn_response_v1'
TOLERANCE=.001


def _numpy():
    try:import numpy as np
    except ImportError as exc:raise ValueError('F32 response plans require the optional numerics dependency') from exc
    return np


def _patch(a):
    patch={'schema':1,'method':'dense_last_ffn_f32_v1','source_sha256':a['source_sha256'],'tensor':a['certificate']['down'],
            'columns':a['columns'],'factors':a['factors'],'training_applied':False}
    if a['inputs'].get('max_columns',128)!=128:patch['max_columns']=a['inputs']['max_columns']
    return patch


def _layout(source,np):
    stamp=source_stat(source)
    if source.stat().st_size>4*1024**3:raise ValueError('F32 source exceeds4GiB')
    with GGUF(source) as model:
        arch=model._meta_scalar('general.architecture')
        if arch not in ('llama','qwen2') or model.tensor_count>4096 or not model.validate()['complete']:raise ValueError('Use complete dense Llama/Qwen2<=4096 tensors')
        layers=model._meta_scalar(arch+'.block_count');width=model._meta_scalar(arch+'.embedding_length');hidden=model._meta_scalar(arch+'.feed_forward_length');eps=model._meta_scalar(arch+'.attention.layer_norm_rms_epsilon')
        if (type(layers) is not int or not 1<=layers<=128 or type(width) is not int or not 1<=width<=4096 or type(hidden) is not int or not 1<=hidden<=8192 or
            type(eps) not in (int,float) or not 1e-12<=eps<=1):raise ValueError('Invalid bounded dense F32 geometry')
        down=model.tensor(f'blk.{layers-1}.ffn_down.weight');outputs=model.tensors(pattern='output*',limit=1000);table={t['name']:t for t in outputs['items']}
        if outputs['has_more'] or set(table)-{'output.weight','output_norm.weight'}:raise ValueError('Final biases/scales excluded')
        readout=table.get('output.weight') or model.tensor('token_embd.weight');normal=table.get('output_norm.weight')
        if down['type'] not in ('F16','F32') or down['dimensions']!=[hidden,width] or not normal or normal['type']!='F32' or normal['dimensions']!=[width]:raise ValueError('Use dense F16/F32 down and F32 RMS')
        _,_,size=geometry(down)
        if down['nbytes']>size*8*1024**2:raise ValueError('F16/F32 down exceeds16/32MiB')
        rw,vocab,_=geometry(readout)
        if rw!=width or vocab<2:raise ValueError('Readout width differs')
        with source.open('rb') as f:f.seek(normal['file_offset']);raw=f.read(normal['nbytes'])
        norm=np.frombuffer(raw,dtype='<f4').astype(float)
        if not np.isfinite(norm).all() or np.max(np.abs(norm))>1e6:raise ValueError('Invalid norm weights')
    if source_stat(source)!=stamp:raise ValueError('Source changed during geometry read')
    return {'architecture':arch,'layers':layers,'width':width,'hidden':hidden,'vocab':vocab,'epsilon':eps,'down':down,'readout':readout,'norm':normal,
            'readout_tied_to_embedding':readout['name']=='token_embd.weight','source_stat':stamp,'norm_sha256':hashlib.sha256(raw).hexdigest()},norm


def _selected(source,tensor,columns,np):
    hidden,rows,size=geometry(tensor);values=[]
    with source.open('rb') as f:
        for row in range(rows):
            f.seek(tensor['file_offset']+size*row*hidden);raw=f.read(size*hidden)
            if len(raw)!=size*hidden:raise ValueError('Truncated source down row')
            values.append(np.frombuffer(raw,dtype='<f2' if size==2 else '<f4').astype(float)[columns])
    return np.asarray(values)


def _derive(cases,calibration_trace_files,columns,calibration_strength,score_gap,max_delta_l2,allowed,max_trace_count=16,max_columns=128,direction_mode="target",max_hard_points=96,max_source_logits=16_000_000,retained_responses=None):
    np=_numpy()
    if direction_mode not in ('target','target_minus_source') or not isinstance(direction_mode,str):raise ValueError('Use target(default) or target_minus_source direction_mode')
    if type(max_columns) is not int or max_columns not in (128,512):raise ValueError('max_columns must be128(default) or explicit512')
    if type(max_trace_count) is not int or max_trace_count not in (16,18,20,21,24):raise ValueError('max_trace_count must be16(default) or explicit18/20/21/24')
    if type(max_hard_points) is not int or max_hard_points not in (96,128):raise ValueError('max_hard_points must be96(default) or explicit128')
    if type(max_source_logits) is not int or max_source_logits not in (16_000_000,20_000_000,24_000_000):raise ValueError('max_source_logits must be16000000(default) or explicit20000000/24000000')
    if retained_responses is not None:
        if (direction_mode!='target_minus_source' or not isinstance(retained_responses,dict) or not 1<=len(retained_responses)<=16 or
            any(not isinstance(k,str) or not k.isascii() or not k.isdecimal() or str(int(k))!=k or
                type(v) not in (int,float) or not math.isfinite(v) or not 0<v<=1e6 for k,v in retained_responses.items())):
            raise ValueError('retained_responses requires1..16 canonical token-ID string keys and positive finite scalars<=1e6 in target_minus_source mode')
    if (not isinstance(cases,list) or not 1<=len(cases)<=max_trace_count or not isinstance(calibration_trace_files,list) or len(calibration_trace_files)>16 or
        any(not isinstance(v,str) for v in calibration_trace_files) or type(calibration_strength) not in (int,float) or not math.isfinite(calibration_strength) or not 0<=calibration_strength<=1000 or
        type(score_gap) not in (int,float) or not math.isfinite(score_gap) or not 0<score_gap<=10 or
        type(max_delta_l2) not in (int,float) or not math.isfinite(max_delta_l2) or not 0<max_delta_l2<=100):
        raise ValueError(f'Use1..{max_trace_count} cases,0..16 calibration traces, strength0..1000, gap(0,10], delta norm(0,100]')
    if any(not isinstance(c,dict) or set(c)-{'trace_file','role','target_token_ids','frame_roles'} or not isinstance(c.get('trace_file'),str) for c in cases):
        raise ValueError('Cases require trace_file and optional role/target_token_ids/frame_roles')
    first=_recording(cases[0]['trace_file'],allowed);source=first['model'];cert,norm=_layout(source,np)
    with_source_hash=sha(source)
    if columns is not None and (not isinstance(columns,list) or not 1<=len(columns)<=max_columns or any(type(c) is not int or not 0<=c<cert['hidden'] for c in columns) or columns!=sorted(set(columns))):
        raise ValueError(f'Explicit columns must be1..{max_columns} sorted distinct hidden indices')
    points=[];calibration=[];traces=[];cal_traces=[];inputs=[];stamps={};tokenizer=None
    def collect(raw,is_calibration=False):
        nonlocal tokenizer
        rec=_recording(raw['trace_file'],allowed);count=len(rec['frames'])
        if is_calibration and count!=1:raise ValueError('Calibration traces must be prefill-only')
        if not is_calibration and len(points)+count>max_hard_points:raise ValueError(f'F32 hard points exceed{max_hard_points}')
        projected=len(points)+count+len(calibration_trace_files) if not is_calibration else len(points)+len(calibration_trace_files)
        if projected*cert['vocab']>max_source_logits:raise ValueError(f'F32 source logits exceed{max_source_logits//1_000_000}M scalars')
        role=raw.get('role','edit');targets=raw.get('target_token_ids');requested=raw.get('frame_roles')
        if role not in ('edit','preserve'):raise ValueError('Use case role edit or preserve')
        if requested is not None and not isinstance(requested,list):raise ValueError('frame_roles must be a list')
        if role=='preserve' and requested is not None and any(v!='preserve' for v in requested):raise ValueError('Preserve cases cannot request edit/auto frames')
        if requested is None:requested=['preserve' if role=='preserve' else 'auto']*count
        if not isinstance(requested,list) or len(requested)!=count or any(v not in ('edit','preserve','auto') for v in requested):raise ValueError('Supply one edit/preserve/auto role per frame')
        path=str(rec['path']);simple={'trace_file':path,'role':role,'target_token_ids':targets}
        found,provenance,stats,tok=_trajectory(simple,source,cert,norm,allowed,np)
        if tokenizer is not None and tok!=tokenizer:raise ValueError('Mixed F32 source tokenizers')
        tokenizer=tok
        for file,stamp in stats.items():
            if file in stamps and stamps[file]!=stamp:raise ValueError('Source/snapshot changed between F32 cases')
            stamps[file]=stamp
        resolved=[];desired=[];source_ids=[]
        for point,requested_role in zip(found,requested):
            original=int(np.argmax(point['logits']));target=point['target'] if role=='edit' else original
            effective=('preserve' if original==target else 'edit') if requested_role=='auto' else requested_role
            if effective=='preserve' and original!=target:raise ValueError('Preserved desired token differs from source argmax')
            point.update(role=effective,target=target if effective=='edit' else None,desired_token=target,source_argmax=original)
            resolved.append(effective);desired.append(target);source_ids.append(original)
        record={**provenance,'frame_roles_requested':requested,'frame_roles':resolved,'desired_token_ids':desired,'source_argmax_ids':source_ids}
        return found,record,{'trace_file':path,'role':role,'target_token_ids':targets,'frame_roles':requested}
    for case in cases:
        found,record,normalized=collect(case);points+=found;traces.append(record);inputs.append(normalized)
    for file in calibration_trace_files:
        found,record,_=collect({'trace_file':file,'role':'preserve'},True);calibration+=found;cal_traces.append(record)
    edits=[v for v in points if v['role']=='edit'];targets=sorted({v['target'] for v in edits})
    if not 1<=len(edits)<=48 or len(targets)>16:raise ValueError('Use1..48 edit frames and<=16 distinct targets; auto may find no edits')
    if retained_responses is not None and set(retained_responses)-{str(t) for t in targets}:raise ValueError('Retained response target absent from edit factors')
    all_points=points+calibration;down_hash=readout_hash=None
    for start,rows,io in _batches(source,cert['down'],[v['x'] for v in all_points]):
        down_hash=io['selected_payload_sha256']
        for v,row in zip(all_points[start:],rows):
            err=float(np.max(np.abs(np.asarray(row)-v['down'])))
            if err>TOLERANCE:raise ValueError('F32-plan source down reconstruction exceeds .001')
            v['reconstruction']['down']=err
    for start,rows,io in _batches(source,cert['readout'],[v['y']*norm*v['scale'] for v in all_points]):
        readout_hash=io['selected_payload_sha256']
        for v,row in zip(all_points[start:],rows):
            err=float(np.max(np.abs(np.asarray(row)-v['logits'])))
            if err>TOLERANCE:raise ValueError('F32-plan full source readout reconstruction exceeds .001')
            v['reconstruction']['readout']=err
    x=np.asarray([v['x'] for v in points]);selection=columns
    if columns is None:
        energy=np.sum(x*x,axis=0);columns=sorted(sorted(range(cert['hidden']),key=lambda c:(-energy[c],c))[:min(max_columns,cert['hidden'])])
    a=x[:,columns];c=np.asarray([v['x'][columns] for v in calibration]);directions=[];rt=cert['readout'];size=2 if rt['type']=='F16' else 4;fmt='<f2' if size==2 else '<f4'
    with source.open('rb') as f:
        for target in targets:
            f.seek(rt['file_offset']+size*cert['width']*target);row=np.frombuffer(f.read(size*cert['width']),dtype=fmt).astype(float)*norm
            if direction_mode=='target_minus_source':
                source_ids={v['source_argmax'] for v in edits if v['target']==target}
                if len(source_ids)!=1:raise ValueError('Contrast target requires one consistent source argmax across its development edit states')
                source_id=next(iter(source_ids));f.seek(rt['file_offset']+size*cert['width']*source_id)
                row=row-np.frombuffer(f.read(size*cert['width']),dtype=fmt).astype(float)*norm
            length=float(np.linalg.norm(row))
            if not math.isfinite(length) or length<1e-12:raise ValueError('Zero/nonfinite desired readout direction')
            directions.append(row/length)
    factors=[]
    for start,rows,_ in _batches(source,rt,[d*norm for d in directions]):
        for target,direction,projection in zip(targets[start:],directions[start:],rows):
            projection=np.asarray(projection);slope=projection[target]-projection;others=np.arange(cert['vocab'])!=target
            interval=None;source_id=None
            if direction_mode=='target':
                if np.any(slope[others]<=1e-12):raise ValueError('F32 target direction cannot separate every vocabulary competitor')
                boost=0.
                for v in edits:
                    if v['target']==target:boost=max(boost,float(np.max(((v['logits']-v['logits'][target])/v['scale']+score_gap)[others]/slope[others])))
                boost+=score_gap
            else:
                source_id=next(v['source_argmax'] for v in edits if v['target']==target)
                required=[((v['logits']-v['logits'][target])/v['scale']+score_gap)[others].tolist() for v in edits if v['target']==target]
                boost,interval=solve_response_interval(slope[others].tolist(),required,cushion=score_gap)
                ids=np.flatnonzero(others)
                for bound in ('lower_active','upper_active'):
                    if interval[bound] is not None:interval[bound]['competitor_token_id']=int(ids[interval[bound]['competitor_index']])
            retained=retained_responses is not None and str(target) in retained_responses
            if retained:
                value=float(retained_responses[str(target)]);lower=interval['lower_bound'];upper=interval['upper_bound']
                if not lower<value or (upper is not None and not value<upper):raise ValueError('Retained response outside strict source-derived feasible interval')
                for requirements_row in required:
                    if any(not math.isfinite(s*value) or s*value<r for s,r in zip(slope[others],requirements_row)):raise ValueError('Retained response fails source-derived scalar inequality')
                boost=value
            responses=[boost if v['target']==target else 0. for v in points]
            if calibration:solution,geometry=solve_metric_response(a.tolist(),responses,c.tolist(),calibration_strength,max_constraints=max_hard_points,**({'max_width':max_columns} if max_columns!=128 else {}))
            else:
                solution,geometry=solve_equalities(a.tolist(),responses,max_constraints=max_hard_points);geometry.update(calibration_rows=0,calibration_strength=0.)
            factor={'target':target,'direction':direction.tolist(),'boost':boost,'solution':solution,'metric_geometry':geometry}
            if interval is not None:factor.update(source_token_id=source_id,response_interval=interval)
            if retained:factor['response_selection']='explicit_retained_scalar'
            factors.append(factor)
    original=_selected(source,cert['down'],columns,np);stored=np.empty_like(original)
    try:
        for row in range(cert['width']):
            for j in range(len(columns)):
                value=original[row,j]+math.fsum(f['direction'][row]*f['solution'][j] for f in factors)
                stored[row,j]=struct.unpack('<f',struct.pack('<f',value))[0]
    except (OverflowError,struct.error) as exc:raise ValueError('Stored F32 coefficient overflow') from exc
    if not np.isfinite(stored).all():raise ValueError('Nonfinite stored F32 coefficients')
    delta=stored-original;delta_norm=math.sqrt(math.fsum(float(v)*float(v) for v in delta.flat))
    if delta_norm>max_delta_l2:raise ValueError('Stored F32 delta exceeds norm bound')
    y=np.asarray([v['y'] for v in points])+a@delta.T;scale=1/np.sqrt(np.mean(y*y,axis=1)+cert['epsilon']);h=y*norm*scale[:,None];checks=[]
    for start,rows,_ in _batches(source,rt,list(h)):
        for i,(v,row) in enumerate(zip(points[start:],rows),start):
            row=np.asarray(row);target=v['target'];error=gap=margin=None
            if target is None:
                error=float(np.max(np.abs(row-v['logits'])))
                if error>TOLERANCE:raise ValueError('Stored F32 fails protected full-vocabulary logits gate')
                if int(np.argmax(row))!=v['desired_token']:raise ValueError('Stored F32 changes protected argmax')
            else:
                margin=float(row[target]-np.max(np.delete(row,target)));gap=margin/float(scale[i])
                if gap<score_gap:raise ValueError('Stored F32 fails pre-RMS target gap')
            checks.append({k:v[k] for k in ('trace','frame','role','target','desired_token','source_argmax','reconstruction')}|
                          {'protected_logits_max_abs':error,'pre_RMS_target_gap':gap,'predicted_scaled_target_margin':margin})
    cert.update(down_sha256=down_hash,readout_sha256=readout_hash)
    artifact={'schema':1,'method':METHOD,'source':str(source),'source_sha256':with_source_hash,'certificate':cert,
        'inputs':{'cases':inputs,'calibration_trace_files':[v['trace_file'] for v in cal_traces],'columns':selection,'calibration_strength':calibration_strength,'score_gap':score_gap,'max_delta_l2':max_delta_l2},
        'cases':traces,'calibration_cases':cal_traces,'columns':columns,'factors':factors,'checks':checks,'snapshot_stats':stamps,
        'delta_l2':delta_norm,'selected_stored_F32_sha256':hashlib.sha256(stored.astype('<f4').tobytes()).hexdigest(),
        'source_checks':[{k:v[k] for k in ('trace','frame','reconstruction')} for v in all_points],
        'training_applied':False,'optimizer_used':False,'gradient_used':False,'healthy_reference_used':False,'native_effect_verified':False,'full_answer_correctness_verified':False,
        'scope':'One sparse-column F32 solution at recorded prefixes. Metadata/other payloads preserved, offsets/storage change. Fresh native and functional checks remain required; no general preservation/capability or efficiency proof.'}
    if max_trace_count!=16:artifact['inputs']['max_trace_count']=max_trace_count
    if max_hard_points!=96:artifact['inputs']['max_hard_points']=max_hard_points
    if max_source_logits!=16_000_000:artifact['inputs']['max_source_logits']=max_source_logits
    if retained_responses is not None:artifact['inputs']['retained_responses']={k:float(v) for k,v in sorted(retained_responses.items(),key=lambda item:int(item[0]))}
    if direction_mode!='target':artifact['inputs']['direction_mode']=direction_mode
    if max_columns!=128:artifact['inputs']['max_columns']=max_columns
    preview=preview_mixed_ffn(source,_patch(artifact));artifact.update(candidate_sha256=preview['sha256'],candidate_bytes=preview['bytes'],changed_numeric_coefficients=preview['changed_numeric_coefficients'])
    if source_stat(source)!=cert['source_stat'] or any(source_stat(Path(f))!=stamp for f,stamp in stamps.items()):raise ValueError('Source/snapshots changed during F32 planning')
    return artifact


def _summary(a):
    return {k:v for k,v in a.items() if k not in ('factors','checks','snapshot_stats','source_checks')}|{
        'factor_count':len(a['factors']),'hard_points':len(a['checks']),'calibration_points':len(a['calibration_cases']),
        'edit_points':sum(v['role']=='edit' for v in a['checks']),'preserve_points':sum(v['role']=='preserve' for v in a['checks']),
        'max_protected_logits_error':max((v['protected_logits_max_abs'] or 0 for v in a['checks']),default=0.),
        'min_pre_RMS_target_gap':min(v['pre_RMS_target_gap'] for v in a['checks'] if v['target'] is not None)}


def plan_float_ffn(cases,output,allowed,calibration_trace_files=None,columns=None,calibration_strength=1000.,score_gap=1.,max_delta_l2=100.,_full=False,max_trace_count=16,max_columns=128,direction_mode="target",max_hard_points=96,max_source_logits=16_000_000,retained_responses=None):
    output=Path(output).absolute() if output is not None else None
    if not _full and (output is None or output.exists() or output.is_symlink()):raise FileExistsError('Use a new F32 receipt path')
    a=_derive(cases,[] if calibration_trace_files is None else calibration_trace_files,columns,calibration_strength,score_gap,max_delta_l2,allowed,max_trace_count=max_trace_count,max_columns=max_columns,direction_mode=direction_mode,max_hard_points=max_hard_points,max_source_logits=max_source_logits,retained_responses=retained_responses)
    if _full:return a
    blob=json.dumps(a,indent=2,allow_nan=False)+'\n'
    if len(blob.encode())>4*1024**2:raise ValueError('F32 receipt exceeds4MiB')
    with output.open('x') as f:f.write(blob)
    return _summary(a)|{'recording_file':str(output)}


def export_float_ffn(recording_file,output,allowed):
    path=allowed(recording_file)
    if path.stat().st_size>4*1024**2:raise ValueError('F32 receipt exceeds4MiB')
    receipt_stamp=source_stat(path);receipt_sha=sha(path);a=json.loads(path.read_text())
    if type(a.get('schema')) is not int or a['schema']!=1 or a.get('method')!=METHOD or not isinstance(a.get('inputs'),dict):raise ValueError('Expected source-bound F32 receipt')
    expected=_derive(**a['inputs'],allowed=allowed)
    if expected!=a:raise ValueError('F32 receipt differs from recomputed source/snapshots/coefficients')
    def final_binding_check():
        if source_stat(path)!=receipt_stamp or sha(path)!=receipt_sha:raise ValueError('F32 receipt changed before publication')
        if sha(allowed(a['source']))!=a['source_sha256']:raise ValueError('F32 source changed before publication')
        for case in a['cases']+a['calibration_cases']:
            for file,digest in case['file_sha256'].items():
                resolved=allowed(file)
                if source_stat(resolved)!=a['snapshot_stats'][file] or sha(resolved)!=digest:raise ValueError('F32 snapshot changed before publication')
    result=export_mixed_ffn_values(allowed(a['source']),_patch(a),output,expected_sha256=a['candidate_sha256'],pre_publish=final_binding_check)
    return {**result,'recording_file':str(path),'source':a['source'],'columns':a['columns'],'candidate_sha256_verified_before_publication':True,
            'receipt_recomputed':True,'source_and_snapshot_bindings_verified_before_publication':True,'native_effect_verified':False,'full_answer_correctness_verified':False}
