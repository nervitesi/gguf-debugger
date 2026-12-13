"""Measured last-SwiGLU gate/up/down attribution from two passive recordings.

Only these three last-FFN matrices may differ. Native input/residual must match;
all selected native gates, up values, activations, outputs and FULL logits are
checked. This is a conserved joint comparison, not an intervention/edit plan.
"""
import math
from pathlib import Path
from .reader import GGUF
from .float_ffn import _layout,_numpy
from .half_ffn import _recording,_trajectory,_batches
from .affine_response import _payload
from .ffn_contrast import _bindings,_verify,_equal,_publish,_residual
from .ffn_matrix_attribution import _aliases
from .provenance import source_stat


def _certificate(path,np):
    cert,norm=_layout(path,np);last=cert['layers']-1
    with GGUF(path) as model:
        parts={part:model.tensor(f'blk.{last}.ffn_{part}.weight') for part in ('gate','up','down','norm')}
        for part in ('gate','up'):
            t=parts[part]
            if t['type'] not in ('F16','F32') or t['dimensions']!=[cert['width'],cert['hidden']] or t['nbytes']>(16 if t['type']=='F16' else 32)*1024**2:
                raise ValueError('Use bounded matching F16/F32 gate/up matrices')
        if parts['norm']['type']!='F32' or parts['norm']['dimensions']!=[cert['width']]:raise ValueError('Require F32 FFN RMS weights')
        entries=[t for start in range(0,model.tensor_count,1000) for t in model.tensors(offset=start,limit=1000)['items']]
        permitted={t['name'] for t in parts.values()}
        if any(t['name'].startswith(f'blk.{last}.ffn_') and t['name'] not in permitted for t in entries):raise ValueError('Biases, scales and auxiliary last-FFN tensors excluded')
    cert['parts']=parts
    return cert,norm


def _isolate(a,b,targets):
    with GGUF(a) as ma,GGUF(b) as mb:
        def table(m):return {t['name']:t for start in range(0,m.tensor_count,1000) for t in m.tensors(offset=start,limit=1000)['items']}
        aa,bb=table(ma),table(mb)
        if set(aa)!=set(bb) or ma.metadata_end!=mb.metadata_end:raise ValueError('SwiGLU tensor set/metadata differ')
        with a.open('rb') as fa,b.open('rb') as fb:
            _equal(fa,fb,0,0,ma.metadata_end)
            for name,t in aa.items():
                u=bb[name]
                if t['dimensions']!=u['dimensions']:raise ValueError('SwiGLU tensor geometry differs')
                if name in targets:continue
                if (t['type'],t['nbytes'])!=(u['type'],u['nbytes']):raise ValueError('Non-SwiGLU payload type differs')
                _equal(fa,fb,t['file_offset'],u['file_offset'],t['nbytes'])
    return len(aa)-3


def _values(path,t,np):
    with path.open('rb') as file:file.seek(t['file_offset']);blob=file.read(t['nbytes'])
    if len(blob)!=t['nbytes']:raise ValueError('Truncated SwiGLU matrix')
    values=np.frombuffer(blob,dtype='<f2' if t['type']=='F16' else '<f4').astype(float)
    if not np.isfinite(values).all() or np.max(np.abs(values))>1e6:raise ValueError('Nonfinite/unbounded SwiGLU weights')
    return values


def _snapshot(rec,cert,index,name,op,size,np):
    frame=rec['frames'][index]
    matches=[(i,e) for i,e in enumerate(rec['events']) if e.get('event')=='tensor' and e.get('name')==name and e.get('phase')==frame['phase'] and e.get('token_position_end_exclusive')==frame['input_position']+1]
    if len(matches)!=1:raise ValueError('Missing/ambiguous SwiGLU checkpoint: '+name)
    i,e=matches[0]
    if e.get('run_id')!=rec['run']['run_id'] or e.get('op')!=op or e.get('shape')!=[size,1,1,1]:raise ValueError('Invalid SwiGLU checkpoint geometry/op/run')
    value=np.asarray(_payload(rec['path'],i,e,rec['run']),dtype=float)
    if not np.isfinite(value).all() or np.max(np.abs(value))>1e6:raise ValueError('Nonfinite/unbounded SwiGLU snapshot')
    return e,value


def _link(e,index,name,identity=None):
    sources=[s for s in e.get('sources',[]) if s.get('source_index')==index and s.get('name')==name]
    if len(sources)!=1 or (identity is not None and sources[0].get('tensor_id')!=identity):raise ValueError('SwiGLU graph dependency mismatch')


def explain_swiglu_change(before_trace_file,after_trace_file,frame_index,token_a,token_b,allowed,top_k=24,output=None):
    if type(frame_index) is not int or not 0<=frame_index<16 or type(top_k) is not int or not 1<=top_k<=64:raise ValueError('Use frame0..15 and top_k1..64')
    if any(type(t) is not int or not 0<=t<262144 for t in (token_a,token_b)) or token_a==token_b:raise ValueError('Use two distinct bounded integer token IDs')
    if any(not isinstance(p,(str,Path)) or not str(p) or len(str(p))>4096 for p in (before_trace_file,after_trace_file)):raise ValueError('Provide bounded trace paths')
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):raise FileExistsError('Use new SwiGLU report path')
    np=_numpy();recs=[_recording(p,allowed) for p in (before_trace_file,after_trace_file)]
    paths=[r['model'] for r in recs];files=[p for r in recs for p in [r['model'],*r['files']]]
    aliases=[]
    for original,r in zip((before_trace_file,after_trace_file),recs):
        aliases.extend([(str(original),str(r['path']),False),(r['run']['source_files'][0]['path'],str(r['model']),False)])
        aliases.extend((str(r['path'])+suffix,str(file),True) for suffix,file in zip(('.data.bin','.logits.bin'),r['files'][1:]))
    sizes={str(p):p.stat().st_size for p in files};_aliases(aliases,sizes,allowed);bindings=_bindings(files)
    layouts=[_certificate(path,np) for path in paths];cert=layouts[0][0];w,n=cert['width'],cert['hidden'];last=cert['layers']-1
    if any(cert[k]!=layouts[1][0][k] for k in ('architecture','layers','width','hidden','vocab','epsilon')):raise ValueError('SwiGLU model geometry differs')
    if max(token_a,token_b)>=cert['vocab']:raise ValueError('SwiGLU token outside vocabulary')
    for rec in recs:
        if rec['run']['tokenizer'].get('vocab_size')!=cert['vocab'] or any(type(t) is not int or not 0<=t<cert['vocab'] for t in rec['run']['prompt_token_ids']+rec['run']['replay_token_ids']):
            raise ValueError('Invalid SwiGLU recorded tokenizer/input token IDs')
    if any(recs[0]['run'].get(k)!=recs[1]['run'].get(k) for k in ('prompt_token_ids','replay_token_ids')) or recs[0]['tokenizer']!=recs[1]['tokenizer'] or len(recs[0]['frames'])!=len(recs[1]['frames']):raise ValueError('Require identical tokenizer/prompt/fixed replay')
    if frame_index>=len(recs[0]['frames']):raise ValueError('SwiGLU frame outside recordings')
    for a,b in zip(recs[0]['frames'],recs[1]['frames']):
        if any(a[k]!=b[k] for k in ('phase','input_position','input_token_id')):raise ValueError('SwiGLU incoming frame histories differ')
    targets={cert['parts'][part]['name'] for part in ('gate','up','down')};unchanged=_isolate(*paths,targets)
    points=[];h=[];g=[];u=[];matrices=[];errors=[];residuals=[];provenance=[]
    for rec,(layout,norm) in zip(recs,layouts):
        pp,prov,_,_=_trajectory({'trace_file':str(rec['path']),'role':'preserve'},rec['model'],layout,norm,allowed,np);point=pp[frame_index]
        he,hv=_snapshot(rec,layout,frame_index,f'ffn_norm-{last}','MUL',w,np)
        ge,gv=_snapshot(rec,layout,frame_index,f'ffn_gate-{last}','MUL_MAT',n,np);ue,uv=_snapshot(rec,layout,frame_index,f'ffn_up-{last}','MUL_MAT',n,np)
        xe,_=_snapshot(rec,layout,frame_index,f'ffn_swiglu-{last}','GLU',n,np)
        for e,part in ((ge,'gate'),(ue,'up')):
            _link(e,0,layout['parts'][part]['name']);_link(e,1,he['name'],he['tensor_id'])
        _link(xe,0,ge['name'],ge['tensor_id']);_link(xe,1,ue['name'],ue['tensor_id'])
        r=_residual(rec,layout,frame_index,np)
        ff_norm=_values(rec['model'],layout['parts']['norm'],np)
        aa={part:_values(rec['model'],layout['parts'][part],np).reshape((w,n) if part=='down' else (n,w)) for part in ('gate','up','down')}
        ga=aa['gate']@hv;ua=aa['up']@hv
        sigmoid=np.empty(n);positive=ga>=0;sigmoid[positive]=1/(1+np.exp(-ga[positive]));e=np.exp(ga[~positive]);sigmoid[~positive]=e/(1+e)
        check={'input_norm':float(np.max(np.abs(hv-r*ff_norm/np.sqrt(np.mean(r*r)+layout['epsilon'])))),
            'gate':float(np.max(np.abs(ga-gv))),'up':float(np.max(np.abs(ua-uv))),
            'SwiGLU':float(np.max(np.abs(ga*sigmoid*ua-point['x']))),'down':float(np.max(np.abs(aa['down']@point['x']-point['down'])))}
        if max(check.values())>.001:raise ValueError('Stored gate/up/SwiGLU/down reconstruction exceeds .001')
        points.append(point);h.append(hv);g.append(gv);u.append(uv);matrices.append(aa);errors.append(check);residuals.append(r);provenance.append(prov)
    if not np.array_equal(h[0],h[1]) or not np.array_equal(residuals[0],residuals[1]):raise ValueError('SwiGLU normalized incoming input/residual differ')
    norm=layouts[0][1];readout=cert['readout'];size=2 if readout['type']=='F16' else 4;read_rows=[]
    with paths[0].open('rb') as file:
        for token in (token_a,token_b):
            file.seek(readout['file_offset']+token*w*size);row=np.frombuffer(file.read(w*size),dtype='<f2' if size==2 else '<f4').astype(float)
            if len(row)!=w or not np.isfinite(row).all():raise ValueError('Invalid SwiGLU readout rows')
            read_rows.append(row)
    contrast=(read_rows[1]-read_rows[0])*norm;xa,xb=(p['x'] for p in points);da,db=(m['down'] for m in matrices)
    down_terms=contrast[:,None]*(db-da)*xa;activation_terms=contrast[:,None]*db*(xb-xa)
    terms=down_terms+activation_terms
    contribution=np.sum(terms,axis=0);down_effect=np.sum(down_terms,axis=0);activation_effect=np.sum(activation_terms,axis=0)
    ya=residuals[0]+da@xa;yb=residuals[1]+db@xb
    scales=[float(1/np.sqrt(np.mean(y*y)+cert['epsilon'])) for y in (ya,yb)]
    gaps=[math.fsum(float(v)*float(y) for v,y in zip(contrast,yy)) for yy in (ya,yb)]
    total=math.fsum(float(v) for v in contribution);positive=math.fsum(float(v) for v in contribution if v>0);negative=math.fsum(float(v) for v in contribution if v<0)
    conservation=max(abs(total-(gaps[1]-gaps[0])),abs(total-positive-negative),abs(total-math.fsum(float(v) for v in down_effect)-math.fsum(float(v) for v in activation_effect)))
    if conservation>1e-10*max(1.,abs(positive)+abs(negative),*map(abs,gaps)):raise ValueError('SwiGLU pre-RMS contributions do not conserve gap')
    predictions=None
    for _,rows,_ in _batches(paths[0],readout,[points[0]['h'],points[1]['h'],ya*norm*scales[0],yb*norm*scales[1]]):predictions=np.asarray(rows,dtype=float)
    native_errors=[float(np.max(np.abs(predictions[i]-points[i]['logits']))) for i in (0,1)]
    nominal_errors=[float(np.max(np.abs(predictions[i+2]-points[i]['logits']))) for i in (0,1)]
    if max(native_errors+nominal_errors)>.001:raise ValueError('FULL SwiGLU native/nominal logits reconstruction exceeds .001')
    nominal_gaps=[float(predictions[i,token_b]-predictions[i,token_a]) for i in (2,3)];native_gaps=[float(p['logits'][token_b]-p['logits'][token_a]) for p in points]
    scaled=total*scales[0];rms=gaps[1]*(scales[1]-scales[0]);scaled_error=abs(scaled+rms-(nominal_gaps[1]-nominal_gaps[0]))
    if scaled_error>1e-9*max(1.,abs(scaled),abs(rms),*map(abs,nominal_gaps)):raise ValueError('SwiGLU RMS decomposition fails conservation')
    top=[]
    for neuron in np.argsort(-np.abs(contribution),kind='stable')[:top_k]:
        j=int(neuron)
        if contribution[j]==0:continue
        row=int(np.argmax(np.abs(terms[:,j])));detail={}
        for part in ('gate','up'):
            wa,wb=matrices[0][part][j],matrices[1][part][j];d=(wb-wa)*h[0];cells=[]
            for i in np.argsort(-np.abs(d),kind='stable')[:3]:
                i=int(i)
                if d[i]==0:continue
                cell={'input_index':i,'input_activation':float(h[0][i]),'before_weight':float(wa[i]),'after_weight':float(wb[i]),'preactivation_delta_term':float(d[i])}
                for label,layout in zip(('before','after'),(layouts[0][0],layouts[1][0])):
                    t=layout['parts'][part];cell[label+'_byte_offset']=t['file_offset']+(j*w+i)*(2 if t['type']=='F16' else 4)
                cells.append(cell)
            detail[part]={'before_native_preactivation':float((g if part=='gate' else u)[0][j]),'after_native_preactivation':float((g if part=='gate' else u)[1][j]),'strongest_changed_input_terms':cells}
        cell={'output_index':row,'before_weight':float(da[row,j]),'after_weight':float(db[row,j]),'pre_RMS_gap_contribution':float(terms[row,j])}
        for label,layout in zip(('before','after'),(layouts[0][0],layouts[1][0])):
            t=layout['parts']['down'];cell[label+'_byte_offset']=t['file_offset']+(row*n+j)*(2 if t['type']=='F16' else 4)
        top.append({'neuron':j,'before_native_activation':float(xa[j]),'after_native_activation':float(xb[j]),'pre_RMS_gap_contribution':float(contribution[j]),
            'down_weight_effect_at_before_activation':float(down_effect[j]),'measured_activation_effect_at_after_down':float(activation_effect[j]),**detail,'strongest_output_cell':cell})
    changed={part:int(np.count_nonzero(matrices[1][part]!=matrices[0][part])) for part in ('gate','up','down')}
    top_sum=math.fsum(t['pre_RMS_gap_contribution'] for t in top)
    result={'schema':1,'method':'paired_native_last_SwiGLU_attribution_v1','before_trace_file':str(recs[0]['path']),'after_trace_file':str(recs[1]['path']),
        'before_model':str(paths[0]),'after_model':str(paths[1]),'frame_index':frame_index,'token_a':token_a,'token_b':token_b,'gap_orientation':'token_b minus token_a',
        'frame':{k:recs[0]['frames'][frame_index][k] for k in ('phase','input_position','input_token_id')},'width':w,'hidden':n,'file_bindings':bindings,'query_provenance':provenance,
        'unchanged_other_payloads_verified':unchanged,'changed_stored_numeric_coefficients':changed,'top_absolute_neurons':top,'positive_neuron_sum':positive,'negative_neuron_sum':negative,
        'total_pre_RMS_gap_change':total,'top_neurons_sum':top_sum,'unlisted_neurons_sum':total-top_sum,'signed_conservation_error':conservation,
        'before_pre_RMS_gap':gaps[0],'after_pre_RMS_gap':gaps[1],'before_RMS_scale':scales[0],'after_RMS_scale':scales[1],
        'FFN_effect_at_before_RMS_scale':scaled,'joint_RMS_effect':rms,'nominal_scaled_gap_change':nominal_gaps[1]-nominal_gaps[0],'scaled_conservation_error':scaled_error,
        'native_before_gap':native_gaps[0],'native_after_gap':native_gaps[1],'native_scaled_gap_change':native_gaps[1]-native_gaps[0],
        'native_argmax_token_ids':[int(np.argmax(v['logits'])) for v in points],'nominal_argmax_token_ids':[int(np.argmax(v)) for v in predictions[2:]],
        'matrix_native_reconstruction_max_abs':errors,'native_hidden_FULL_head_max_abs':native_errors,'nominal_FULL_head_native_max_abs':nominal_errors,
        'same_incoming_normalized_input_and_residual_verified':True,'native_before_after_execution_verified':True,'all_three_stored_matrices_verified':True,
        'natural_generation_verified':False,'individual_neuron_intervention_verified':False,'full_answer_correctness_verified':False,'new_native_execution':False,
        'new_weight_plan':False,'model_files_modified':False,'training_applied':False,'query_results_cached':False,
        'scope':'Measured same-prefix last-FFN change. Split uses (Dafter-Dbefore)*activation_before plus Dafter*(activation_after-activation_before); latter includes native activation rounding. Signed neurons conserve NOMINAL pre-RMS gap; common RMS change separate. Native endpoint/full-vocabulary checks bound rounding error. No independent neuron ablation, safe edit, weight plan or whole-answer proof.'}
    def final_verify():
        _aliases(aliases,sizes,allowed);_verify(bindings,allowed);_aliases(aliases,sizes,allowed)
        if any(source_stat(allowed(f))!=b['stat'] for f,b in bindings.items()):raise ValueError('SwiGLU inputs changed during final verification')
    if output is not None:result['recording_file']=str(Path(output).absolute());_publish(output,result,final_verify)
    else:final_verify()
    return result
