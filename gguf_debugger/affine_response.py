"""Response-only scalar intervals for a verified sparse dense-Llama structure.

Reads only the broken model and its native fixed-prefix activations. The static
certificate proves zero downstream branches and a fixed first attention map in
real arithmetic. FP32 reductions/F16 KV rounding are not certified over a whole
interval: the selected F32 value MUST be validated in fresh native generation.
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

from .logits import _read_index,_read_row
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _output_model
from .traces import iter_events,_read_activation


def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def certificate(source):
    source=Path(source);stamp=source_stat(source)
    with GGUF(source) as model:
        layers=model._meta_scalar('llama.block_count');width=model._meta_scalar('llama.embedding_length')
        heads=model._meta_scalar('llama.attention.head_count');kv=model._meta_scalar('llama.attention.head_count_kv')
        eps=model._meta_scalar('llama.attention.layer_norm_rms_epsilon')
        if (model._meta_scalar('general.architecture')!='llama' or type(layers) is not int or not 1<=layers<=8 or
                type(width) is not int or not 1<=width<=512 or type(heads) is not int or not 1<=heads<=width or
                heads!=kv or width%heads or type(eps) not in (int,float) or not 1e-12<=eps<=1 or
                not model.validate()['complete']):raise ValueError('Unsupported dense-Llama structural family')
        names={'token_embd.weight','output_norm.weight','output.weight'}
        suffixes=['attn_norm','ffn_norm','attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down']
        names|={f'blk.{i}.{s}.weight' for i in range(layers) for s in suffixes}
        entries=model.tensors(limit=1000)['items']
        if {t['name'] for t in entries}!=names:raise ValueError('Certificate excludes biases, experts, adapters and additional tensor structures')
        total=sum(t['nbytes'] or 0 for t in entries)
        if total>64*1024**2 or any(t['type']!='F32' for t in entries):raise ValueError('Use F32 tensors with <=64MiB parameter payload')
        tensors={t['name']:t for t in entries};out=tensors['output.weight']
        if len(out['dimensions'])!=2 or out['dimensions'][0]!=width or not 2<=out['dimensions'][1]<=1024:
            raise ValueError('Unsupported output geometry/vocabulary')
        vocab=out['dimensions'][1]
        if tensors['token_embd.weight']['dimensions']!=[width,vocab]:raise ValueError('Embedding/output geometry differs')
        matrices={};hashes={};zeros=[]
        with source.open('rb') as f:
            for name,t in tensors.items():
                f.seek(t['file_offset']);raw=f.read(t['nbytes'])
                if len(raw)!=t['nbytes']:raise ValueError('Truncated certificate tensor')
                hashes[name]=hashlib.sha256(raw).hexdigest()
                zero_required=(name.startswith('blk.') and ('.ffn_gate.' in name or '.ffn_up.' in name or '.ffn_down.' in name or
                                '.attn_q.' in name or '.attn_k.' in name or
                                (not name.startswith('blk.0.') and ('.attn_v.' in name or '.attn_output.' in name))))
                if zero_required:
                    if raw!=bytes(len(raw)):raise ValueError('Nonzero downstream/QK/FFN branch invalidates the structural certificate: '+name)
                    zeros.append(name)
                else:
                    values=array('f',raw)
                    if sys.byteorder!='little':values.byteswap()
                    limit=1e6 if name=='output.weight' else 100
                    if not all(math.isfinite(v) and abs(v)<=limit for v in values):raise ValueError('Unbounded/nonfinite certificate coefficient')
                    matrices[name]=values
        for name in ('blk.0.attn_v.weight','blk.0.attn_output.weight'):
            if tensors[name]['dimensions']!=[width,width]:raise ValueError('First attention must have square V/O matrices')
        norm=matrices['output_norm.weight']
        if len(norm)!=width:raise ValueError('Unsupported output RMSNorm')
        wo=matrices['blk.0.attn_output.weight']
        rows=[r for r in range(width) if any(wo[j*width+r]!=0 for j in range(width))]
        if not 1<=len(rows)<=16:raise ValueError('Use1..16 active first-attention value channels')
        if source_stat(source)!=stamp:raise ValueError('Source changed during structural verification')
        summary={'family':'zero_downstream_dense_llama_v1','layers':layers,'width':width,'heads':heads,'vocab':vocab,
                 'rms_epsilon':eps,'active_value_rows':rows,'zero_tensors_verified':zeros,'tensor_sha256':hashes,
                 'parameter_payload_bytes_read':total,'source_stat':stamp,
                 'real_arithmetic_structure_verified':True,'native_rounding_certified_for_interval':False,
                 'assumption':'One entry of layer0 V; downstream attention and FFN branches are identically zero; final RMSNorm has a common positive scale.'}
        return summary,matrices,tensors


def _payload(trace,index,event,run):
    if (event.get('dtype')!='f32' or event.get('capture_partial') or event.get('capture_layout')!='ggml_logical_axis_0_fastest' or
            event.get('captured_bytes')!=4*math.prod(event['shape']) or event['captured_bytes']>1024**2):
        raise ValueError('Complete bounded F32 affine-path captures required')
    return _read_activation(trace,index,event,run['tensor_data_byte_order'],0,event['captured_bytes']//4)['values']


def _points(case,allowed,cert,matrices):
    path=allowed(case['trace_file'])
    if path.stat().st_size>8*1024**2:raise ValueError('Affine trace exceeds8MiB')
    events=list(iter_events(path,max_scan_bytes=8*1024**2));run=events[0]
    if (run.get('event')!='run' or run.get('interactive') or run.get('adapter_files') or run.get('gate_key_execution') or
            len(run.get('source_files',[]))!=1 or run.get('source_files',[{}])[0].get('stat')!=cert['source_stat'] or
            any(e.get('event') in ('debug_edit','debug_modify') for e in events)):
        raise ValueError('Use unedited passive traces of the single structurally verified source')
    source=allowed(run['source_files'][0]['path'])
    if source_stat(source)!=cert['source_stat']:raise ValueError('Affine trace source changed')
    files=[path,allowed(str(path)+'.data.bin'),allowed(str(path)+'.logits.bin')]
    stamps={str(p):source_stat(p) for p in [*files,source]}
    if files[1].stat().st_size>16*1024**2 or files[2].stat().st_size>16*1024**2:raise ValueError('Affine sidecar budget exceeded')
    path,run,frames,logits,tokenizer=_read_index(path)
    targets=case.get('target_token_ids')
    if targets is None:
        terminal=run.get('eot_token_id',-1)
        if terminal<0:terminal=run.get('eos_token_id',-1)
        targets=[*run['replay_token_ids'],terminal]
    if (not isinstance(targets,list) or len(targets)!=len(frames) or not 1<=len(targets)<=16 or
            any(type(t) is not int or not 0<=t<cert['vocab'] for t in targets) or targets[:-1]!=run['replay_token_ids']):
        raise ValueError('Desired token sequence must match the recorded forced prefixes')
    width=cert['width'];history=[];points=[]
    with logits.open('rb') as f:
        for step,(frame,target) in enumerate(zip(frames,targets)):
            def get(name,shape=None,op=None):
                found=[(i,e) for i,e in enumerate(events) if e.get('event')=='tensor' and e.get('name')==name and
                       e.get('phase')==frame['phase'] and e.get('token_position_end_exclusive')==frame['input_position']+1 and
                       (shape is None or e.get('shape')==shape) and (op is None or e.get('op')==op)]
                if len(found)!=1:raise ValueError('Missing/ambiguous affine checkpoint: '+name)
                i,e=found[0];return e,_payload(path,i,e,run)
            _,x=get('attn_norm-0',op='MUL')
            if len(x)%width:raise ValueError('Unsupported first normalization layout')
            history.extend([x[i:i+width] for i in range(0,len(x),width)])
            if len(history)!=frame['input_position']+1 or len(history)>64:raise ValueError('Unsupported captured KV/input history')
            if not all(type(v) in (int,float) and math.isfinite(v) and abs(v)<=1e4 for row in history for v in row):raise ValueError('Invalid affine input')
            pe,p=get('kq_soft_max-0');keys,queries,heads,last=pe['shape']
            if heads!=cert['heads'] or last!=1 or keys<len(history):raise ValueError('Unsupported attention probability axes')
            probabilities=[]
            for h in range(heads):
                start=(h*queries+queries-1)*keys;values=p[start:start+keys]
                if any(abs(v-1/len(history))>1e-6 for v in values[:len(history)]) or any(v!=0 for v in values[len(history):]):
                    raise ValueError('Actual attention is not the verified uniform map')
                probabilities.append(values[:len(history)])
            _,y=get('l_out-'+str(cert['layers']-1),[width,1,1,1])
            _,h=get('result_norm',[width,1,1,1])
            if not all(math.isfinite(v) for v in y+h):raise ValueError('Nonfinite affine endpoint')
            scale=1/math.sqrt(dot(y,y)/width+cert['rms_epsilon']);norm=matrices['output_norm.weight']
            if max(abs(a-scale*n*b) for a,n,b in zip(h,norm,y))>.001:raise ValueError('Final normalization does not match the verified RMS path')
            e=matrices['token_embd.weight'];last_id=frame['input_token_id'];expected=list(e[last_id*width:(last_id+1)*width])
            wv=matrices['blk.0.attn_v.weight'];wo=matrices['blk.0.attn_output.weight']
            betas={}
            for row in cert['active_value_rows']:
                head=row//(width//heads);probs=probabilities[head]
                value=math.fsum(prob*dot(wv[row*width:(row+1)*width],input_values) for prob,input_values in zip(probs,history))
                for j in range(width):expected[j]+=wo[j*width+row]*value
                betas[str(row)]=[math.fsum(prob*input_values[c] for prob,input_values in zip(probs,history)) for c in range(width)]
            if max(abs(a-b) for a,b in zip(y,expected))>.001:raise ValueError('Recorded state fails the nominal affine-path reconstruction')
            f.seek(frame['offset_bytes']);z=list(_read_row(f,cert['vocab'],run['tensor_data_byte_order']))
            out=matrices['output.weight'];base=[dot(out[t*width:(t+1)*width],[n*v for n,v in zip(norm,y)]) for t in range(cert['vocab'])]
            if not all(math.isfinite(v) for v in z) or max(abs(a-scale*b) for a,b in zip(z,base))>.001:
                raise ValueError('Recorded logits fail source readout reconstruction')
            points.append({'trace':str(path),'step':step,'target':target,'base_scores':base,'betas':betas,
                           'context_length':len(history),'reconstruction_max_abs':max(abs(a-b) for a,b in zip(y,expected))})
    hashes={str(p):sha(p) for p in files}
    if any(source_stat(Path(p))!=stamp for p,stamp in stamps.items()):raise ValueError('Affine snapshot changed while reading')
    return points,{'trace_file':str(path),'target_token_ids':targets,'file_sha256':hashes}


def intersect_argmax(points,slopes,gap,bound):
    low,high=-bound,bound
    for point,slope in zip(points,slopes):
        target=point['target'];base=point['base_scores']
        for other in range(len(base)):
            if other==target:continue
            a=slope[target]-slope[other];b=base[other]-base[target]+gap
            if abs(a)<1e-14:
                if b>0:return None
            elif a>0:low=max(low,b/a)
            else:high=min(high,b/a)
            if low>high:return None
    return low,high


def plan_affine_response(cases,output,allowed,candidate_columns=None,score_gap=.25,max_abs_delta=10.,_full=False):
    if (not isinstance(cases,list) or not 1<=len(cases)<=8 or not math.isfinite(score_gap) or not 0<score_gap<=10 or
            not math.isfinite(max_abs_delta) or not 0<max_abs_delta<=100):raise ValueError('Invalid bounded affine-response request')
    first=allowed(cases[0]['trace_file']);run=next(iter_events(first));source=allowed(run['source_files'][0]['path'])
    cert,matrices,tensors=certificate(source)
    columns=list(range(min(8,cert['width']))) if candidate_columns is None else candidate_columns
    if (not isinstance(columns,list) or not 1<=len(columns)<=128 or len(set(columns))!=len(columns) or
            any(type(c) is not int or not 0<=c<cert['width'] for c in columns)):raise ValueError('Invalid affine candidate columns')
    points=[];traces=[]
    for case in cases:
        p,t=_points(case,allowed,cert,matrices);points+=p;traces.append(t)
    if len(points)>16:raise ValueError('Use at most16 prediction points')
    width=cert['width'];vocab=cert['vocab'];norm=matrices['output_norm.weight'];wo=matrices['blk.0.attn_output.weight'];out=matrices['output.weight']
    candidates=[];diagnostics=[]
    for row in cert['active_value_rows']:
        direction=[wo[j*width+row]*norm[j] for j in range(width)]
        projection=[dot(out[t*width:(t+1)*width],direction) for t in range(vocab)]
        for column in columns:
            slopes=[[v*p['betas'][str(row)][column] for v in projection] for p in points]
            interval=intersect_argmax(points,slopes,score_gap,max_abs_delta)
            if interval is None:
                diagnostics.append({'row':row,'column':column,'status':'infeasible'});continue
            low,high=interval;delta=(low+high)/2;old=matrices['blk.0.attn_v.weight'][row*width+column]
            value=struct.unpack('<f',struct.pack('<f',old+delta))[0];stored=value-old
            margins=[p['base_scores'][p['target']]+stored*s[p['target']]-max(v+stored*d for i,(v,d) in enumerate(zip(p['base_scores'],s)) if i!=p['target']) for p,s in zip(points,slopes)]
            if not math.isfinite(value) or any(v<score_gap for v in margins):
                diagnostics.append({'row':row,'column':column,'status':'F32_margin_failure'});continue
            candidates.append({'row':row,'column':column,'before':old,'after_f32':value,'delta_f32':stored,
                               'nominal_delta_interval':[low,high],'nominal_weight_interval':[old+low,old+high],
                               'predicted_unnormalized_score_gaps':margins})
            diagnostics.append({'row':row,'column':column,'status':'feasible','nominal_delta_interval':[low,high]})
    if len(candidates)!=1:raise ValueError('No feasible single V entry' if not candidates else 'Ambiguous affine entry; add response constraints')
    if source_stat(source)!=cert['source_stat']:raise ValueError('Source changed during response inversion')
    selected=candidates[0]
    artifact={'schema':1,'method':'source_only_affine_response_v1','source':str(source),'source_stat':cert['source_stat'],
              'certificate':cert,'cases':traces,'candidate_columns':columns,'score_gap':score_gap,'max_abs_delta':max_abs_delta,
              'selected':selected,'candidate_diagnostics':diagnostics,'prediction_points':len(points),
              'tensor':'blk.0.attn_v.weight','file_offset':tensors['blk.0.attn_v.weight']['file_offset']+4*(selected['row']*width+selected['column']),
              'reference_model_or_activations_used':False,'training_applied':False,'gradient_used':False,'optimizer_used':False,
              'native_rounding_certified_for_interval':False,'native_effect_verified':False,'full_answer_correctness_verified':False,
              'selection':'Midpoint of the feasible real-arithmetic delta interval, rounded to F32. Not a unique globally correct value.',
              'scope':'Restricted structurally verified sparse Llama path; native FP32/F16 execution and full responses require fresh validation.'}
    if _full:return artifact
    with Path(output).open('x') as f:json.dump(artifact,f,indent=2,allow_nan=False);f.write('\n')
    return artifact|{'recording_file':str(Path(output).resolve())}


def export_affine_response(recording_file,output,allowed):
    path=allowed(recording_file)
    if path.stat().st_size>4*1024**2:raise ValueError('Affine plan exceeds4MiB')
    a=json.loads(path.read_text())
    if a.get('method')!='source_only_affine_response_v1':raise ValueError('Expected source-only affine response plan')
    expected=plan_affine_response(a['cases'],None,allowed,candidate_columns=a['candidate_columns'],score_gap=a['score_gap'],max_abs_delta=a['max_abs_delta'],_full=True)
    if a!=expected:raise ValueError('Affine plan differs from recomputed source-only constraints')
    source=allowed(a['source']);output=Path(output).absolute();offset=a['file_offset'];selected=a['selected']
    if output.resolve()==source:raise ValueError('Refuse source overwrite')
    with _output_model(output) as out:
        with source.open('rb') as original:
            remaining=offset
            while remaining:
                chunk=original.read(min(1024**2,remaining))
                if not chunk:raise ValueError('Truncated affine source')
                out.write(chunk);remaining-=len(chunk)
            if original.read(4)!=struct.pack('<f',selected['before']):raise ValueError('Source coefficient changed')
            out.write(struct.pack('<f',selected['after_f32']));shutil.copyfileobj(original,out,1024**2)
        out.flush();out.seek(0);position=changed=0
        with source.open('rb') as original,os.fdopen(os.dup(out.fileno()),'rb') as check:
            while True:
                x,y=original.read(1024**2),check.read(1024**2)
                if len(x)!=len(y):raise ValueError('Affine export size differs')
                if not x:break
                if x!=y:
                    for i,(v,w) in enumerate(zip(x,y)):
                        if v!=w:
                            changed+=1
                            if not offset<=position+i<offset+4:raise ValueError('Collateral affine export change')
                position+=len(x)
        if source_stat(source)!=a['source_stat']:raise ValueError('Source changed during affine export')
    return {'file':str(output.resolve()),'source':str(source),'recording_file':str(path),'tensor':a['tensor'],
            'row':selected['row'],'column':selected['column'],'before':selected['before'],'after_f32':selected['after_f32'],
            'file_offset':offset,'changed_bytes':changed,'all_other_file_bytes_identical':True,
            'reference_model_or_activations_used':False,'native_effect_verified':False,'full_answer_correctness_verified':False}
