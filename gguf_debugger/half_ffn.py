"""Algebraic sparse-column F16 last-FFN plans with complete provenance.

Source-only nominal inversion, not training or a globally optimal/unique repair.
Fresh native replay/free generation remains mandatory after export. NumPy is an
optional runtime dependency, loaded only when this bounded method is called.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

from .affine_response import _payload
from .fp_dense import geometry,products
from .last_ffn import sha
from .logits import _read_index
from .output_inverse import solve_equalities
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model
from .traces import iter_events

TOLERANCE=.001


def _numpy():
    try:import numpy as np
    except ImportError as exc:raise ValueError('F16 response plans require the optional numerics dependency') from exc
    return np


def _layout(source,np):
    stamp=source_stat(source)
    if source.stat().st_size>4*1024**3:raise ValueError('F16 source exceeds4GiB')
    with GGUF(source) as model:
        arch=model._meta_scalar('general.architecture')
        if arch not in ('llama','qwen2') or not model.validate()['complete']:raise ValueError('Use complete dense Llama/Qwen2')
        layers=model._meta_scalar(arch+'.block_count');width=model._meta_scalar(arch+'.embedding_length')
        hidden=model._meta_scalar(arch+'.feed_forward_length');eps=model._meta_scalar(arch+'.attention.layer_norm_rms_epsilon')
        if (type(layers) is not int or not 1<=layers<=128 or type(width) is not int or not 1<=width<=4096 or
            type(hidden) is not int or not 1<=hidden<=8192 or type(eps) not in (int,float) or not 1e-12<=eps<=1):
            raise ValueError('Unsupported bounded F16 last-FFN geometry')
        down=model.tensor(f'blk.{layers-1}.ffn_down.weight')
        outputs=model.tensors(pattern='output*',limit=1000)
        tensors={t['name']:t for t in outputs['items']}
        if outputs['has_more'] or set(tensors)-{'output.weight','output_norm.weight'}:raise ValueError('Final biases/scales are excluded')
        readout=tensors.get('output.weight') or model.tensor('token_embd.weight');norm=tensors.get('output_norm.weight')
        if (down['type']!='F16' or down['dimensions']!=[hidden,width] or down['nbytes']>16*1024**2 or
            not norm or norm['type']!='F32' or norm['dimensions']!=[width]):raise ValueError('Use F16 down matrix<=16MiB and F32 final RMS weights')
        geometry(down);rw,vocab,_=geometry(readout)
        if rw!=width or vocab<2:raise ValueError('Readout geometry differs from final FFN')
        with source.open('rb') as f:
            f.seek(norm['file_offset']);raw=f.read(norm['nbytes'])
        norm_values=np.frombuffer(raw,dtype='<f4').astype(np.float64)
        if not np.isfinite(norm_values).all() or np.max(np.abs(norm_values))>1e6:raise ValueError('Invalid final norm coefficients')
    if source_stat(source)!=stamp:raise ValueError('F16 source changed during directory inspection')
    return {'architecture':arch,'layers':layers,'width':width,'hidden':hidden,'vocab':vocab,'epsilon':eps,
        'down':down,'readout':readout,'norm':norm,'readout_tied_to_embedding':readout['name']=='token_embd.weight',
        'source_stat':stamp,'norm_sha256':hashlib.sha256(raw).hexdigest()},norm_values


def _recording(file,allowed):
    path=allowed(file)
    if path.stat().st_size>8*1024**2:raise ValueError('Half-FFN trace exceeds8MiB')
    events=list(iter_events(path,max_scan_bytes=8*1024**2))
    if not events or len(events)>4096 or events[0].get('event')!='run':raise ValueError('Use bounded native half-FFN traces')
    run=events[0]
    if (len(run.get('source_files',[]))!=1 or run.get('adapter_files') or run.get('gate_key_execution') or
        run.get('compact_path_execution') or run.get('interactive') or run.get('n_predict')!=0 or
        any(e.get('event') in ('debug_edit','debug_modify') for e in events)):
        raise ValueError('Use unedited passive single-source fixed-prefix half-FFN traces')
    info=run['source_files'][0];source=allowed(info['path'])
    if source_stat(source)!=info.get('stat'):raise ValueError('Source changed since half-FFN capture')
    data=allowed(str(path)+'.data.bin');logits=allowed(str(path)+'.logits.bin');files=[path,data,logits]
    if data.stat().st_size>1024**2 or logits.stat().st_size>16*1024**2:raise ValueError('Half-FFN sidecars exceed bounded sizes')
    stamps={str(p):source_stat(p) for p in [*files,source]}
    _,run,frames,logits,tokenizer=_read_index(path)
    count=run.get('prompt_token_count')
    if (type(count) is not int or not 1<=count<=4096 or count!=len(run['prompt_token_ids']) or not 1<=len(frames)<=16):
        raise ValueError('Use <=4096 prompt tokens and1..16 prediction frames')
    norms=[(i,e) for i,e in enumerate(events) if e.get('event')=='tensor' and e.get('name')=='result_norm']
    keys=[(e.get('phase'),e.get('token_position_end_exclusive')) for _,e in norms]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate half-FFN final normalization checkpoint')
    prefill=[(i,e) for i,e in norms if e.get('phase')=='prefill'];previous=0
    first_logit_index=next(i for i,e in enumerate(events) if e.get('event')=='logits')
    for index,e in prefill:
        start,end=e.get('token_position_start'),e.get('token_position_end_exclusive')
        if (type(start) is not int or type(end) is not int or start!=previous or not start<end<=count or
            index>=first_logit_index or e.get('run_id')!=run['run_id']):
            raise ValueError('Invalid prefill microbatch checkpoint spans/order')
        previous=end
    if previous!=count:raise ValueError('Prefill checkpoints do not cover the complete prompt')
    expected={(e['phase'],e['input_position']+1) for e in frames}
    unused=[(i,e) for i,e in norms if (e.get('phase'),e.get('token_position_end_exclusive')) not in expected]
    if any(e.get('phase')!='prefill' or not e['token_position_end_exclusive']<count for _,e in unused):
        raise ValueError('Extra non-prefill half-FFN checkpoint without a logits frame')
    return {'path':path,'run':run,'model':source,'files':files,'stats':stamps,'frames':frames,'logits':logits,
        'events':events,'tokenizer':tokenizer,'discarded_prefill_checkpoints':len(unused)}


def _trajectory(case,source,cert,norm,allowed,np):
    if not isinstance(case,dict) or set(case)-{'trace_file','role','target_token_ids'} or case.get('role') not in ('edit','preserve'):
        raise ValueError('Cases require trace_file, role edit/preserve and optional target_token_ids')
    first=_recording(case['trace_file'],allowed)
    if first['model']!=source or first['run']['source_files'][0]['stat']!=cert['source_stat']:raise ValueError('Mixed or stale F16 source identity')
    path=first['path'];events=first['events'];run=first['run']
    for index,e in enumerate(events):
        if e.get('event')=='tensor' and e.get('name')=='result_norm':
            if e.get('op')!='MUL' or e.get('shape')!=[cert['width'],1,1,1] or e.get('run_id')!=run['run_id']:
                raise ValueError('Invalid full prefill/decode normalization checkpoint')
            values=np.asarray(_payload(path,index,e,run),dtype=np.float64)
            if not np.isfinite(values).all():raise ValueError('Nonfinite final normalization checkpoint')
    if len(events)>4096:raise ValueError('F16 trace exceeds4096 events')
    frames=first['frames'];logit_file=first['logits'];tokenizer=first['tokenizer'];targets=case.get('target_token_ids')
    if case['role']=='edit' and targets is None:raise ValueError('Edit cases require desired token IDs, including their final recorded target')
    if targets is not None and (not isinstance(targets,list) or len(targets)!=len(frames) or
        any(type(t) is not int or not 0<=t<cert['vocab'] for t in targets) or targets[:-1]!=run['replay_token_ids']):
        raise ValueError('Desired/expected token IDs must match every recorded fixed prefix')
    raw=logit_file.read_bytes();dtype='<f4' if run['tensor_data_byte_order']=='little' else '>f4';points=[]
    for step,frame in enumerate(frames):
        def get(name,op,size):
            matched=[(i,e) for i,e in enumerate(events) if e.get('event')=='tensor' and e.get('name')==name and e.get('op')==op and
                e.get('phase')==frame['phase'] and e.get('token_position_end_exclusive')==frame['input_position']+1]
            if len(matched)!=1:raise ValueError('Missing/ambiguous half-FFN graph checkpoint: '+name)
            i,e=matched[0]
            if e.get('run_id')!=run['run_id'] or e.get('shape')!=[size,1,1,1]:raise ValueError('Use complete single-token graph snapshots from this run')
            values=np.asarray(_payload(path,i,e,run),dtype=np.float64)
            if not np.isfinite(values).all() or np.max(np.abs(values))>1e6:raise ValueError('Nonfinite/unbounded half-FFN activation')
            return e,values
        last=cert['layers']-1;w=cert['width'];hidden=cert['hidden']
        xe,x=get(f'ffn_swiglu-{last}','GLU',hidden);de,d=get(f'ffn_out-{last}','MUL_MAT',w)
        re,r=get(f'ffn_inp-{last}','ADD',w);ye,y=get(f'l_out-{last}','ADD',w);_,h=get('result_norm','MUL',w)
        def link(e,index,name,identity=None):
            found=[s for s in e.get('sources',[]) if s.get('source_index')==index and s.get('name')==name]
            if len(found)!=1 or (identity is not None and found[0].get('tensor_id')!=identity):raise ValueError('Half-FFN graph dependency mismatch')
        link(de,0,cert['down']['name']);link(de,1,xe['name'],xe['tensor_id']);link(ye,0,de['name'],de['tensor_id']);link(ye,1,re['name'],re['tensor_id'])
        z=np.frombuffer(raw,dtype=dtype,count=cert['vocab'],offset=frame['offset_bytes']).astype(np.float64)
        if not np.isfinite(z).all():raise ValueError('Nonfinite half-FFN source logits')
        scale=1/np.sqrt(np.mean(y*y)+cert['epsilon'])
        errors={'residual':float(np.max(np.abs(y-r-d))),'normalization':float(np.max(np.abs(scale*y*norm-h)))}
        if max(errors.values())>TOLERANCE:raise ValueError('Half-FFN source residual/RMS reconstruction exceeds .001')
        if case['role']=='preserve' and targets is not None and int(np.argmax(z))!=targets[step]:raise ValueError('Declared protected sequence is not the source greedy prefix')
        points.append({'trace':str(path),'frame':step,'role':case['role'],'target':targets[step] if case['role']=='edit' else None,
            'x':x,'down':d,'y':y,'h':h,'logits':z,'scale':float(scale),'reconstruction':errors})
    files=first['files'];stamps={str(p):source_stat(p) for p in [*files,source]}
    if any(stamps[p]!=s for p,s in first['stats'].items()):raise ValueError('Half-FFN snapshot changed while reading')
    return points,{'trace_file':str(path),'role':case['role'],'target_token_ids':targets,
        'run_id':run['run_id'],'discarded_prefill_checkpoints':first['discarded_prefill_checkpoints'],'file_sha256':{str(p):sha(p) for p in files}},stamps,tokenizer


def _batches(source,tensor,vectors):
    # products bounds both vector count and returned scalar count. Never load
    # the large readout matrix or retain all candidate predictions at once.
    rows=tensor['dimensions'][1];size=max(1,min(32,2_000_000//rows))
    for start in range(0,len(vectors),size):
        values,io=products(source,tensor,[v.tolist() for v in vectors[start:start+size]],engine='numpy')
        yield start,values,io


def _selected(source,tensor,columns,np):
    hidden,rows=tensor['dimensions'];old=[]
    with source.open('rb') as f:
        for row in range(rows):
            f.seek(tensor['file_offset']+2*row*hidden);raw=f.read(2*hidden)
            if len(raw)!=2*hidden:raise ValueError('Truncated half-FFN row')
            old.append(np.frombuffer(raw,dtype='<f2').astype(np.float64)[columns])
    return np.asarray(old)


def _matrix(source,cert,columns,values,np):
    t=cert['down']
    with source.open('rb') as f:f.seek(t['file_offset']);raw=f.read(t['nbytes'])
    if len(raw)!=t['nbytes']:raise ValueError('Truncated half-FFN matrix')
    matrix=np.frombuffer(raw,dtype='<f2').reshape(cert['width'],cert['hidden']).copy()
    if not np.isfinite(matrix).all():raise ValueError('Nonfinite source half-FFN matrix')
    matrix[:,columns]=values.astype('<f2');return matrix,raw


def _virtual_sha(source,tensor,replacement):
    h=hashlib.sha256()
    with source.open('rb') as f:
        remaining=tensor['file_offset']
        while remaining:
            block=f.read(min(1024**2,remaining))
            if not block:raise ValueError('Truncated source before half-FFN matrix')
            h.update(block);remaining-=len(block)
        h.update(replacement);f.seek(tensor['file_offset']+tensor['nbytes'])
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def plan_half_ffn(cases,output,allowed,column_count=128,score_gap=1.,max_delta_l2=100.,_full=False):
    np=_numpy()
    if (not isinstance(cases,list) or not 1<=len(cases)<=12 or type(column_count) is not int or not 1<=column_count<=128 or
        type(score_gap) not in (int,float) or not math.isfinite(score_gap) or not 0<score_gap<=10 or
        type(max_delta_l2) not in (int,float) or not math.isfinite(max_delta_l2) or not 0<max_delta_l2<=100):
        raise ValueError('Use1..12 cases,1..128 columns, gap(0,10] and delta norm(0,100]')
    if any(not isinstance(c,dict) or not isinstance(c.get('trace_file'),str) for c in cases):raise ValueError('Cases require a trace_file string')
    first=_recording(cases[0]['trace_file'],allowed);source=first['model'];cert,norm=_layout(source,np)
    if column_count>cert['hidden']:raise ValueError('Requested columns exceed the hidden width')
    source_hash=sha(source);points=[];traces=[];stamps={};tokenizer=None
    for case in cases:
        p,t,s,tok=_trajectory(case,source,cert,norm,allowed,np)
        if tokenizer is not None and tok!=tokenizer:raise ValueError('Mixed source tokenizers')
        tokenizer=tok
        if len(points)+len(p)>64 or (len(points)+len(p))*cert['vocab']>16_000_000:raise ValueError('Use<=64 points and<=16M source logits')
        for file,stamp in s.items():
            if file in stamps and stamps[file]!=stamp:raise ValueError('Half-FFN source/snapshot changed between cases')
            stamps[file]=stamp
        points+=p;traces.append(t)
    edits=[p for p in points if p['role']=='edit'];targets=sorted({p['target'] for p in edits})
    if not 1<=len(edits)<=32 or len(targets)>12:raise ValueError('Use1..32 edit points and<=12 distinct desired tokens')
    down_hash=readout_hash=None
    for start,rows,io in _batches(source,cert['down'],[p['x'] for p in points]):
        down_hash=io['selected_payload_sha256']
        for p,row in zip(points[start:start+len(rows)],rows):
            err=float(np.max(np.abs(np.asarray(row)-p['down'])))
            if err>TOLERANCE:raise ValueError('Half-FFN source down reconstruction exceeds .001')
            p['reconstruction']['down']=err
    for start,rows,io in _batches(source,cert['readout'],[p['y']*norm*p['scale'] for p in points]):
        readout_hash=io['selected_payload_sha256']
        for p,row in zip(points[start:start+len(rows)],rows):
            err=float(np.max(np.abs(np.asarray(row)-p['logits'])))
            if err>TOLERANCE:raise ValueError('Half-FFN full source readout reconstruction exceeds .001')
            p['reconstruction']['readout']=err
    x=np.asarray([p['x'] for p in points]);energy=np.sum(x*x,axis=0)
    columns=sorted(sorted(range(cert['hidden']),key=lambda c:(-energy[c],c))[:column_count]);a=x[:,columns]
    directions=[];rt=cert['readout'];rw=cert['width'];fmt='<f2' if rt['type']=='F16' else '<f4';size=2 if rt['type']=='F16' else 4
    with source.open('rb') as f:
        for target in targets:
            f.seek(rt['file_offset']+size*rw*target);raw=f.read(size*rw)
            if len(raw)!=size*rw:raise ValueError('Truncated desired token readout row')
            e=np.frombuffer(raw,dtype=fmt).astype(np.float64)*norm;length=float(np.linalg.norm(e))
            if not math.isfinite(length) or length<1e-12:raise ValueError('Zero/nonfinite desired token direction')
            directions.append(e/length)
    factors=[]
    for start,projections,_ in _batches(source,rt,[d*norm for d in directions]):
        for target,direction,projection in zip(targets[start:],directions[start:],projections):
            projection=np.asarray(projection);slope=projection[target]-projection;others=np.arange(cert['vocab'])!=target
            if np.any(slope[others]<=1e-12):raise ValueError('Declared desired readout direction does not separate every competitor')
            boost=0.
            for p in edits:
                if p['target']==target:boost=max(boost,float(np.max(((p['logits']-p['logits'][target])/p['scale']+score_gap)[others]/slope[others])))
            boost+=score_gap;responses=[boost if p['target']==target else 0. for p in points]
            solution,g=solve_equalities(a.tolist(),responses,max_constraints=64)
            factors.append({'target':target,'direction':direction.tolist(),'boost':boost,'solution':solution,'geometry':g})
    old=_selected(source,cert['down'],columns,np);delta=sum(np.outer(f['direction'],f['solution']) for f in factors)
    with np.errstate(over='ignore',invalid='ignore'):stored=(old+delta).astype('<f2').astype(np.float64)
    if not np.isfinite(stored).all():raise ValueError('Stored F16 coefficients overflow')
    actual_delta=stored-old;delta_norm=float(np.linalg.norm(actual_delta))
    if not math.isfinite(delta_norm) or delta_norm>max_delta_l2:raise ValueError('Stored F16 delta exceeds L2 bound')
    new_y=np.asarray([p['y'] for p in points])+a@actual_delta.T
    new_scale=1/np.sqrt(np.mean(new_y*new_y,axis=1)+cert['epsilon']);new_h=new_y*norm*new_scale[:,None];checks=[]
    for start,rows,_ in _batches(source,rt,list(new_h)):
        for i,(p,row) in enumerate(zip(points[start:start+len(rows)],rows),start):
            row=np.asarray(row);target=p['target'];error=gap=margin=None
            if target is None:
                error=float(np.max(np.abs(row-p['logits'])))
                if error>TOLERANCE:raise ValueError('Stored F16 coefficients fail protected full-vocabulary logits gate')
            else:
                margin=float(row[target]-np.max(np.delete(row,target)));gap=margin/float(new_scale[i])
                if gap<score_gap:raise ValueError('Stored F16 coefficients fail nominal pre-RMS target gap')
            checks.append({k:p[k] for k in ('trace','frame','role','target','reconstruction')}|
                {'protected_logits_max_abs':error,'nominal_pre_RMS_target_gap':gap,'predicted_scaled_target_margin':margin})
    matrix,_=_matrix(source,cert,columns,stored,np);candidate_hash=_virtual_sha(source,cert['down'],matrix.tobytes())
    if source_stat(source)!=cert['source_stat'] or any(source_stat(Path(p))!=s for p,s in stamps.items()):raise ValueError('Source or snapshot changed during F16 planning')
    cert['down_sha256']=down_hash;cert['readout_sha256']=readout_hash
    artifact={'schema':1,'method':'sparse_half_ffn_response_v1','source':str(source),'source_sha256':source_hash,
        'certificate':cert,'cases':traces,'column_count':column_count,'columns':columns,'score_gap':score_gap,'max_delta_l2':max_delta_l2,
        'delta_l2':delta_norm,'factors':factors,'checks':checks,'selected_matrix_stored_half_sha256':hashlib.sha256(stored.astype('<f2').tobytes()).hexdigest(),
        'candidate_sha256':candidate_hash,'snapshot_stats':stamps,'training_applied':False,'optimizer_used':False,'gradient_used':False,
        'healthy_reference_used':False,'native_effect_verified':False,'full_answer_correctness_verified':False,
        'scope':'One algebraic solution in declared sparse columns, not a unique/global optimum. All logits checked only at recorded prefixes; fresh native replay/free answers and broader tests remain required.'}
    if _full:return artifact
    with Path(output).open('x') as f:json.dump(artifact,f,indent=2,allow_nan=False);f.write('\n')
    return _summary(artifact)|{'recording_file':str(Path(output).resolve())}


def _summary(a):
    return {k:v for k,v in a.items() if k not in ('factors','checks','snapshot_stats')}|{
        'factor_count':len(a['factors']),'prediction_points':len(a['checks']),
        'max_protected_logits_error':max((c['protected_logits_max_abs'] or 0 for c in a['checks']),default=0),
        'min_pre_RMS_target_gap':min(c['nominal_pre_RMS_target_gap'] for c in a['checks'] if c['target'] is not None)}


def export_half_ffn(recording_file,output,allowed):
    np=_numpy();path=allowed(recording_file)
    if path.stat().st_size>4*1024**2:raise ValueError('F16 plan exceeds4MiB')
    a=json.loads(path.read_text())
    if a.get('method')!='sparse_half_ffn_response_v1':raise ValueError('Expected sparse F16 last-FFN plan')
    cases=[{k:c[k] for k in ('trace_file','role','target_token_ids')} for c in a['cases']]
    expected=plan_half_ffn(cases,None,allowed,column_count=a['column_count'],score_gap=a['score_gap'],max_delta_l2=a['max_delta_l2'],_full=True)
    if a!=expected:raise ValueError('F16 plan differs from recomputed source/snapshots/coefficients')
    source=allowed(a['source']);output=Path(output).absolute();cert=a['certificate'];t=cert['down'];cols=a['columns']
    if source==output.resolve():raise ValueError('Refuse source overwrite')
    old=_selected(source,t,cols,np);delta=sum(np.outer(f['direction'],f['solution']) for f in a['factors'])
    stored=(old+delta).astype('<f2');matrix,original_raw=_matrix(source,cert,cols,stored,np)
    if hashlib.sha256(stored.tobytes()).hexdigest()!=a['selected_matrix_stored_half_sha256']:raise ValueError('Stored F16 patch differs')
    original=np.frombuffer(original_raw,dtype='<u2').reshape(cert['width'],cert['hidden']);bits=matrix.view('<u2')
    changed_coefficients=int(np.count_nonzero(bits!=original));start=t['file_offset'];end=start+t['nbytes'];owned=set(cols)
    with _output_model(output) as f:
        with source.open('rb') as src:shutil.copyfileobj(src,f,1024**2)
        f.seek(start);f.write(matrix.tobytes());f.flush();f.seek(0);position=changed=0;digest=hashlib.sha256()
        with source.open('rb') as src,os.fdopen(os.dup(f.fileno()),'rb') as check:
            while True:
                x,y=src.read(1024**2),check.read(1024**2)
                if len(x)!=len(y):raise ValueError('F16 export size differs')
                if not x:break
                digest.update(y)
                if x!=y:
                    for i,(v,w) in enumerate(zip(x,y)):
                        if v!=w:
                            offset=position+i
                            if not start<=offset<end or ((offset-start)//2)%cert['hidden'] not in owned:raise ValueError('Collateral F16 file-byte change')
                            changed+=1
                position+=len(x)
        if digest.hexdigest()!=a['candidate_sha256']:raise ValueError('F16 output differs from planned whole-file SHA')
        if source_stat(source)!=cert['source_stat'] or any(source_stat(Path(p))!=s for p,s in a['snapshot_stats'].items()):raise ValueError('Source/snapshot changed during F16 export')
    return {'file':str(output.resolve()),'source':str(source),'recording_file':str(path),'sha256':a['candidate_sha256'],
        'tensor':t['name'],'columns':cols,'changed_coefficients':changed_coefficients,'changed_file_bytes':changed,
        'all_unowned_file_bytes_identical':True,'source_unchanged':True,'training_applied':False,'native_effect_verified':False,
        'full_answer_correctness_verified':False}
