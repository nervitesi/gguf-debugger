"""Direct algebraic response edits inside the last dense FFN, without training.

The actual native graph must bind the FFN hidden input, down-projection and
residual. Earlier nonlinear branches may stay active. Guarantees are nominal
and finite-prefix only; every export needs fresh native generation validation.
"""
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys

from .affine_response import _payload
from .output_inverse import _snapshot,dot,solve_equalities
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model
from .traces import iter_events


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()


def _model(path):
    stamp=source_stat(path)
    with GGUF(path) as model:
        layers=model._meta_scalar('llama.block_count');width=model._meta_scalar('llama.embedding_length')
        hidden=model._meta_scalar('llama.feed_forward_length');eps=model._meta_scalar('llama.attention.layer_norm_rms_epsilon')
        if (model._meta_scalar('general.architecture')!='llama' or type(layers) is not int or not 1<=layers<=8 or
            type(width) is not int or not 1<=width<=512 or type(hidden) is not int or not 1<=hidden<=2048 or
            type(eps) not in (int,float) or not 1e-12<=eps<=1 or not model.validate()['complete']):
            raise ValueError('Use bounded dense F32 Llama with an explicit last FFN')
        items=model.tensors(limit=1000)['items'];tensors={t['name']:t for t in items}
        names={'token_embd.weight','output.weight','output_norm.weight'}|{
            f'blk.{i}.{s}.weight' for i in range(layers) for s in
            ('attn_norm','ffn_norm','attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down')}
        if set(tensors)!=names or any(t['type']!='F32' for t in items) or sum(t['nbytes'] for t in items)>64*1024**2:
            raise ValueError('Use canonical untied F32 tensors <=64MiB; biases/experts/scales excluded')
        output=tensors['output.weight'];vocab=output['dimensions'][-1]
        if output['dimensions']!=[width,vocab] or not 2<=vocab<=1024 or tensors['output_norm.weight']['dimensions']!=[width]:
            raise ValueError('Unsupported final readout')
        name=f'blk.{layers-1}.ffn_down.weight';down=tensors[name]
        if down['dimensions']!=[hidden,width]:raise ValueError('Unsupported FFN down geometry')
        matrices={};hashes={}
        with Path(path).open('rb') as f:
            for key in (name,'output.weight','output_norm.weight'):
                t=tensors[key];f.seek(t['file_offset']);raw=f.read(t['nbytes'])
                if len(raw)!=t['nbytes']:raise ValueError('Truncated last-FFN coefficient payload')
                values=array('f',raw)
                if sys.byteorder!='little':values.byteswap()
                if not all(math.isfinite(v) and abs(v)<=1e6 for v in values):raise ValueError('Nonfinite/unbounded coefficients')
                matrices[key]=values;hashes[key]=hashlib.sha256(raw).hexdigest()
    if source_stat(path)!=stamp:raise ValueError('Source changed during final FFN inspection')
    return {'layers':layers,'width':width,'hidden':hidden,'vocab':vocab,'epsilon':eps,'tensor':name,
            'file_offset':down['file_offset'],'nbytes':down['nbytes'],'tensor_sha256':hashes,'source_stat':stamp},matrices


def _trajectory(file,role,allowed,cert,matrices,source):
    first=_snapshot(file,allowed,frame_index=0);events=list(iter_events(first['path'],max_scan_bytes=8*1024**2))
    run=first['run'];length=1+len(run['replay_token_ids']);last=cert['layers']-1
    if (first['model']!=source or run.get('compact_path_execution') or
            run['source_files'][0]['stat']!=cert['source_stat']):
        raise ValueError('Mixed last-FFN source identity')
    terminal=run.get('eot_token_id',-1)
    if terminal<0:terminal=run.get('eos_token_id',-1)
    targets=[*run['replay_token_ids'],terminal]
    width=cert['width'];hidden=cert['hidden'];norm=matrices['output_norm.weight'];out=matrices['output.weight']
    points=[]
    for step in range(length):
        p=first if step==0 else _snapshot(file,allowed,frame_index=step)
        if len(p['activation'])!=width or len(p['logits'])!=cert['vocab']:
            raise ValueError('Native activation/logit dimensions differ from source readout')
        def get(name,op,size):
            found=[(i,e) for i,e in enumerate(events) if e.get('event')=='tensor' and e.get('name')==name and
                e.get('op')==op and e.get('phase')==p['frame']['phase'] and
                e.get('token_position_end_exclusive')==p['frame']['input_position']+1]
            if len(found)!=1:raise ValueError('Missing/ambiguous last-FFN graph checkpoint: '+name)
            i,e=found[0]
            if e.get('shape')!=[size,1,1,1]:raise ValueError('Use one selected last-layer token per prediction')
            v=_payload(p['path'],i,e,run)
            if not all(math.isfinite(x) and abs(x)<=1e6 for x in v):raise ValueError('Invalid FFN activation')
            return e,v
        xe,x=get(f'ffn_swiglu-{last}','GLU',hidden)
        de,d=get(f'ffn_out-{last}','MUL_MAT',width)
        re,residual=get(f'ffn_inp-{last}','ADD',width)
        ye,y=get(f'l_out-{last}','ADD',width)
        def source(e,index,name,identity=None):
            found=[s for s in e.get('sources',[]) if s.get('source_index')==index and s.get('name')==name]
            if len(found)!=1 or (identity is not None and found[0].get('tensor_id')!=identity):
                raise ValueError('Last-FFN native graph dependency mismatch')
        source(de,0,cert['tensor']);source(de,1,xe['name'],xe['tensor_id'])
        source(ye,0,de['name'],de['tensor_id']);source(ye,1,re['name'],re['tensor_id'])
        w=matrices[cert['tensor']]
        computed=[dot(w[j*hidden:(j+1)*hidden],x) for j in range(width)]
        errors={'down':max(abs(a-b) for a,b in zip(d,computed)),
                'residual':max(abs(a-b-c) for a,b,c in zip(y,d,residual))}
        scale=1/math.sqrt(dot(y,y)/width+cert['epsilon'])
        expected_h=[v*n*scale for v,n in zip(y,norm)]
        errors['normalization']=max(abs(a-b) for a,b in zip(expected_h,p['activation']))
        scores=[dot(out[t*width:(t+1)*width],[v*n for v,n in zip(y,norm)]) for t in range(cert['vocab'])]
        errors['readout']=max(abs(a-scale*b) for a,b in zip(p['logits'],scores))
        if max(errors.values())>.001:raise ValueError('Source nominal final-path reconstruction exceeds .001')
        target=targets[step] if role=='edit' else None
        if role=='edit' and (type(target) is not int or not 0<=target<cert['vocab']):raise ValueError('Missing desired replay/EOS target')
        points.append({'x':x,'y':y,'logits':p['logits'],'scores':scores,'target':target,'role':role,
            'trace':str(p['path']),'step':step,'reconstruction_errors':errors})
    for file,stamp in first['stats'].items():
        if source_stat(Path(file))!=stamp:raise ValueError('Last-FFN snapshot changed')
    return points,{'trace_file':str(first['path']),'role':role,
                   'file_sha256':{str(f):sha(f) for f in first['files']}}


def _matrix(cert,matrices,factors):
    width,hidden=cert['width'],cert['hidden'];old=matrices[cert['tensor']];new=[];squares=[]
    for row in range(width):
        for col in range(hidden):
            delta=math.fsum(f['direction'][row]*f['hidden_solution'][col] for f in factors)
            value=struct.unpack('<f',struct.pack('<f',old[row*hidden+col]+delta))[0]
            if not math.isfinite(value):raise ValueError('Last-FFN F32 coefficient overflow')
            new.append(value);squares.append((value-old[row*hidden+col])**2)
    return new,math.sqrt(math.fsum(squares))


def plan_last_ffn(edit_trace_files,preserve_trace_files,output,allowed,score_gap=1.,max_delta_l2=100.,_full=False):
    if (not isinstance(edit_trace_files,list) or not edit_trace_files or not isinstance(preserve_trace_files,list) or
        len(edit_trace_files)+len(preserve_trace_files)>8 or not math.isfinite(score_gap) or not 0<score_gap<=10 or
        not math.isfinite(max_delta_l2) or not 0<max_delta_l2<=1000):raise ValueError('Use <=8 traces and bounded positive gap/delta norm')
    first=_snapshot(edit_trace_files[0],allowed,frame_index=0);source=first['model'];cert,matrices=_model(source)
    points=[];traces=[]
    for role,files in [('edit',edit_trace_files),('preserve',preserve_trace_files)]:
        for file in files:
            p,t=_trajectory(file,role,allowed,cert,matrices,source)
            if len(points)+len(p)>64:raise ValueError('Use <=64 total fixed-prefix prediction points')
            points+=p;traces.append(t)
    if sum(p['role']=='edit' for p in points)>16:raise ValueError('Use <=16 edit prediction points')
    width=cert['width'];out=matrices['output.weight'];norm=matrices['output_norm.weight']
    effective=[[out[t*width+j]*norm[j] for j in range(width)] for t in range(cert['vocab'])]
    factors=[]
    for target in sorted({p['target'] for p in points if p['role']=='edit'}):
        direction=effective[target];length=math.sqrt(dot(direction,direction))
        if length<1e-12:raise ValueError('Zero desired readout direction')
        direction=[v/length for v in direction];slopes=[dot(v,direction) for v in effective]
        boost=0.
        for p in points:
            if p['target']!=target:continue
            for other in range(cert['vocab']):
                if other==target:continue
                slope=slopes[target]-slopes[other]
                if slope<=1e-12:raise ValueError('Desired readout direction does not separate all competitors')
                boost=max(boost,(p['scores'][other]-p['scores'][target]+score_gap)/slope)
        # A deterministic interior value, not native-result selection or fitting.
        boost+=score_gap
        responses=[boost if p['target']==target else 0. for p in points]
        solution,geometry=solve_equalities([p['x'] for p in points],responses,max_constraints=64)
        factors.append({'target_token_id':target,'direction':direction,'boost':boost,'hidden_solution':solution,'geometry':geometry})
    new,delta_norm=_matrix(cert,matrices,factors)
    if delta_norm>max_delta_l2:raise ValueError('Last-FFN delta exceeds requested L2 bound')
    old=matrices[cert['tensor']];predictions=[]
    for p in points:
        shift=[dot([a-b for a,b in zip(new[j*cert['hidden']:(j+1)*cert['hidden']],old[j*cert['hidden']:(j+1)*cert['hidden']])],p['x']) for j in range(width)]
        y=[a+b for a,b in zip(p['y'],shift)];scale=1/math.sqrt(dot(y,y)/width+cert['epsilon'])
        scores=[dot(e,y) for e in effective];logits=[v*scale for v in scores]
        target=p['target'];gap=None if target is None else scores[target]-max(v for i,v in enumerate(scores) if i!=target)
        preserve_error=max(abs(a-b) for a,b in zip(logits,p['logits'])) if target is None else None
        if gap is not None and gap<score_gap:raise ValueError('Rounded last-FFN matrix fails nominal score gap')
        if preserve_error is not None and preserve_error>.001:raise ValueError('Rounded matrix fails protected prefix logits')
        predictions.append({k:p[k] for k in ('trace','step','role','target','reconstruction_errors')}|
            {'predicted_logits':logits,'nominal_gap_before_RMS':gap,'protected_logit_max_abs':preserve_error})
    if source_stat(source)!=cert['source_stat']:raise ValueError('Source changed during last-FFN planning')
    artifact={'schema':1,'method':'direct_last_ffn_response_v1','source':str(source),'certificate':cert,
        'traces':traces,'score_gap':score_gap,'max_delta_l2':max_delta_l2,'delta_l2':delta_norm,'factors':factors,
        'new_matrix_sha256':hashlib.sha256(struct.pack('<'+str(len(new))+'f',*new)).hexdigest(),'predictions':predictions,
        'training_applied':False,'optimizer_used':False,'gradient_used':False,'healthy_reference_used':False,
        'native_effect_verified':False,'full_answer_correctness_verified':False,
        'scope':'Nominal fixed-prefix last dense FFN edit. Earlier nonlinear branches may stay active. Native rounding, free answers and generalization require independent tests.'}
    if _full:return artifact
    with Path(output).open('x') as f:json.dump(artifact,f,indent=2,allow_nan=False);f.write('\n')
    return _summary(artifact)|{'recording_file':str(Path(output).resolve())}


def _summary(artifact):
    return {k:v for k,v in artifact.items() if k not in ('factors','predictions')}|{
        'factor_count':len(artifact['factors']),'prediction_points':len(artifact['predictions'])}


def export_last_ffn(recording_file,output,allowed):
    path=allowed(recording_file)
    if path.stat().st_size>4*1024**2:raise ValueError('Last-FFN plan exceeds4MiB')
    a=json.loads(path.read_text())
    if a.get('method')!='direct_last_ffn_response_v1':raise ValueError('Expected direct last-FFN response plan')
    expected=plan_last_ffn([t['trace_file'] for t in a['traces'] if t['role']=='edit'],
        [t['trace_file'] for t in a['traces'] if t['role']=='preserve'],None,allowed,
        score_gap=a['score_gap'],max_delta_l2=a['max_delta_l2'],_full=True)
    if a!=expected:raise ValueError('Last-FFN plan differs from recomputed coefficients/provenance')
    source=allowed(a['source']);output=Path(output).absolute()
    if output.resolve()==source:raise ValueError('Refuse source overwrite')
    cert,matrices=_model(source);new,_=_matrix(cert,matrices,a['factors'])
    raw=struct.pack('<'+str(len(new))+'f',*new);offset=cert['file_offset'];end=offset+len(raw)
    with _output_model(output) as out:
        with source.open('rb') as f:
            shutil.copyfileobj(f,out,1024**2)
        out.seek(offset);out.write(raw);out.flush();out.seek(0);position=changed=0
        with source.open('rb') as original,os.fdopen(os.dup(out.fileno()),'rb') as check:
            while True:
                x,y=original.read(1024**2),check.read(1024**2)
                if len(x)!=len(y):raise ValueError('Last-FFN export size differs')
                if not x:break
                for i,(v,w) in enumerate(zip(x,y)):
                    if v!=w:
                        changed+=1
                        if not offset<=position+i<end:raise ValueError('Collateral last-FFN export change')
                position+=len(x)
        if source_stat(source)!=cert['source_stat']:raise ValueError('Source changed during last-FFN export')
    return {'file':str(output.resolve()),'source':str(source),'tensor':cert['tensor'],'changed_bytes':changed,
        'all_other_file_bytes_identical':True,'delta_l2':a['delta_l2'],'training_applied':False,
        'native_effect_verified':False,'full_answer_correctness_verified':False}
