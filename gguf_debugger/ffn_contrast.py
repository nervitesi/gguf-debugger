"""Bounded, source-bound signed-cell attribution of one observed FFN change.

Compare real stored F16/F32 last-down coefficients at a shared native prefix.
No solve, edit, intervention, training or native execution. Contributions are
linear before the common final RMS scale, which is reported separately.
"""
import heapq
import json
import math
import os
from pathlib import Path
import tempfile

from .affine_response import _payload
from .float_ffn import _layout,_numpy
from .half_ffn import _recording,_trajectory,_batches
from .last_ffn import sha
from .provenance import source_stat
from .reader import GGUF

TOLERANCE=.001


def _bindings(paths):
    result={}
    for path in paths:
        key=str(path)
        if key in result:continue
        stamp=source_stat(path);digest=sha(path)
        if source_stat(path)!=stamp:raise ValueError('Contrast input changed while binding')
        result[key]={'stat':stamp,'sha256':digest}
    return result


def _verify(bindings,allowed):
    for file,identity in bindings.items():
        path=allowed(file)
        if source_stat(path)!=identity['stat'] or sha(path)!=identity['sha256'] or source_stat(path)!=identity['stat']:
            raise ValueError('Contrast source/snapshot changed before publication')


def _equal(f,g,left,right,count):
    f.seek(left);g.seek(right)
    while count:
        size=min(count,1048576);a,b=f.read(size),g.read(size)
        if len(a)!=size or len(b)!=size or a!=b:raise ValueError('Contrast requires identical metadata and all non-down tensor payloads')
        count-=size


def _unchanged(before,after,down):
    with GGUF(before) as a,GGUF(after) as b:
        def table(m):return {t['name']:t for start in range(0,m.tensor_count,1000) for t in m.tensors(offset=start,limit=1000)['items']}
        x,y=table(a),table(b)
        if set(x)!=set(y) or a.metadata_end!=b.metadata_end:raise ValueError('Contrast tensor set/metadata differs')
        with before.open('rb') as f,after.open('rb') as g:
            _equal(f,g,0,0,a.metadata_end)
            for name,t in x.items():
                u=y[name]
                if t['dimensions']!=u['dimensions']:raise ValueError('Contrast tensor dimensions differ')
                if name==down:continue
                if t['type']!=u['type'] or t['nbytes']!=u['nbytes']:raise ValueError('Contrast non-down dtype differs')
                _equal(f,g,t['file_offset'],u['file_offset'],t['nbytes'])
    return len(x)-1


def _residual(rec,cert,index,np):
    frame=rec['frames'][index];name=f"ffn_inp-{cert['layers']-1}"
    matches=[(i,e) for i,e in enumerate(rec['events']) if e.get('event')=='tensor' and e.get('name')==name and e.get('phase')==frame['phase'] and e.get('token_position_end_exclusive')==frame['input_position']+1]
    if len(matches)!=1:raise ValueError('Missing shared residual checkpoint')
    i,e=matches[0];return np.asarray(_payload(rec['path'],i,e,rec['run']))


def _publish(path,result,verify):
    path=Path(path).absolute()
    if path.exists() or path.is_symlink():raise FileExistsError('Use a new contrast report path')
    blob=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
    if len(blob)>256*1024:raise ValueError('Contrast report exceeds256KiB')
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
        verify();os.link(tmp,path)
    finally:os.unlink(tmp)


def explain_ffn_change(before_trace_file,after_trace_file,frame_index,token_a,token_b,allowed,top_k=24,output=None):
    """Attribute b-minus-a gap change, not correctness or safe per-cell edits."""
    if type(frame_index) is not int or not 0<=frame_index<16 or type(top_k) is not int or not 1<=top_k<=64:
        raise ValueError('Use frame_index0..15 and top_k1..64')
    if type(token_a) is not int or type(token_b) is not int or min(token_a,token_b)<0 or token_a==token_b:
        raise ValueError('Use two distinct nonnegative integer token IDs')
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):raise FileExistsError('Use a new contrast report path')
    np=_numpy();pre=[_recording(f,allowed) for f in (before_trace_file,after_trace_file)]
    bindings=_bindings([p for rec in pre for p in [rec['model'],*rec['files']]])
    recs=[_recording(f,allowed) for f in (before_trace_file,after_trace_file)]
    if any(a['model']!=b['model'] or a['files']!=b['files'] for a,b in zip(pre,recs)):raise ValueError('Contrast input paths changed')
    for rec in recs:
        if any(source_stat(p)!=bindings[str(p)]['stat'] for p in [rec['model'],*rec['files']]):raise ValueError('Contrast inputs changed after binding')
    layouts=[_layout(rec['model'],np) for rec in recs];cert,norm=layouts[0];other,other_norm=layouts[1]
    for key in ('architecture','layers','width','hidden','vocab','epsilon'):
        if cert[key]!=other[key]:raise ValueError('Contrast model geometry differs')
    if max(token_a,token_b)>=cert['vocab']:raise ValueError('Contrast token outside vocabulary')
    runs=[rec['run'] for rec in recs]
    if any(runs[0].get(k)!=runs[1].get(k) for k in ('prompt_token_ids','replay_token_ids')) or recs[0]['tokenizer']!=recs[1]['tokenizer'] or len(recs[0]['frames'])!=len(recs[1]['frames']):
        raise ValueError('Contrast requires identical tokenizer, prompt and fixed replay')
    if frame_index>=len(recs[0]['frames']):raise ValueError('Contrast frame outside recording')
    untouched=_unchanged(recs[0]['model'],recs[1]['model'],cert['down']['name'])
    points=[];provenance=[]
    for rec,(layout,normal) in zip(recs,layouts):
        found,prov,_,_=_trajectory({'trace_file':str(rec['path']),'role':'preserve'},rec['model'],layout,normal,allowed,np)
        points.append(found[frame_index]);provenance.append(prov)
    first,last=points
    if not np.array_equal(first['x'],last['x']) or not np.array_equal(_residual(recs[0],cert,frame_index,np),_residual(recs[1],other,frame_index,np)):
        raise ValueError('Contrast requires identical incoming activations and residual')
    if not np.array_equal(norm,other_norm):raise ValueError('Contrast norm differs')
    readout=cert['readout'];size=2 if readout['type']=='F16' else 4;read_rows=[]
    with recs[0]['model'].open('rb') as f:
        for token in (token_a,token_b):
            f.seek(readout['file_offset']+token*cert['width']*size);row=np.frombuffer(f.read(cert['width']*size),dtype='<f2' if size==2 else '<f4').astype(float)
            if not np.isfinite(row).all():raise ValueError('Nonfinite contrast readout')
            read_rows.append(row)
    contrast=(read_rows[1]-read_rows[0])*norm;x=first['x'];hidden=cert['hidden'];heap=[];row_sums=[];positives=[];negatives=[];dy=[];reconstruction=[0.,0.];changed=nonzero=0
    with recs[0]['model'].open('rb') as f,recs[1]['model'].open('rb') as g:
        for row in range(cert['width']):
            weights=[]
            for stream,layout in ((f,cert),(g,other)):
                t=layout['down'];stride=2 if t['type']=='F16' else 4;stream.seek(t['file_offset']+row*hidden*stride);values=np.frombuffer(stream.read(hidden*stride),dtype='<f2' if stride==2 else '<f4').astype(float)
                if len(values)!=hidden or not np.isfinite(values).all():raise ValueError('Nonfinite/truncated contrast coefficients')
                weights.append(values)
            a,b=weights;delta=b-a;changed+=int(np.count_nonzero(delta));terms=contrast[row]*delta*x
            if not np.isfinite(terms).all():raise ValueError('Nonfinite contrast contributions')
            row_sums.append(math.fsum(float(v) for v in terms));positives.append(math.fsum(float(v) for v in terms if v>0));negatives.append(math.fsum(float(v) for v in terms if v<0));nonzero+=int(np.count_nonzero(terms));dy.append(math.fsum(float(v) for v in delta*x))
            for i,weight in enumerate(weights):reconstruction[i]=max(reconstruction[i],abs(math.fsum(float(v) for v in weight*x)-points[i]['down'][row]))
            for col in np.argsort(-np.abs(terms),kind='stable')[:top_k]:
                col=int(col);value=float(terms[col])
                if value==0:continue
                record={'row':row,'column':col,'source_weight':float(a[col]),'edited_weight':float(b[col]),'delta_weight':float(delta[col]),'activation':float(x[col]),'readout_contrast':float(contrast[row]),'pre_RMS_gap_contribution':value,
                        'source_byte_offset':cert['down']['file_offset']+(row*hidden+col)*(2 if cert['down']['type']=='F16' else 4),'candidate_byte_offset':other['down']['file_offset']+(row*hidden+col)*(2 if other['down']['type']=='F16' else 4)}
                entry=(abs(value),-row,-col,record)
                if len(heap)<top_k:heapq.heappush(heap,entry)
                elif entry[:3]>heap[0][:3]:heapq.heapreplace(heap,entry)
    if max(reconstruction)>TOLERANCE:raise ValueError('Contrast source down reconstruction exceeds .001')
    for rec,(layout,_),point in zip(recs,layouts,points):
        for _,rows,_ in _batches(rec['model'],layout['readout'],[point['h']]):
            if float(np.max(np.abs(np.asarray(rows[0])-point['logits'])))>TOLERANCE:raise ValueError('Contrast full source logits reconstruction exceeds .001')
    predicted_y=first['y']+np.asarray(dy);state_error=float(np.max(np.abs(predicted_y-last['y'])))
    predicted_scale=float(1/np.sqrt(np.mean(predicted_y*predicted_y)+cert['epsilon']));predicted_h=predicted_y*norm*predicted_scale
    for _,rows,_ in _batches(recs[0]['model'],readout,[predicted_h]):logits_error=float(np.max(np.abs(np.asarray(rows[0])-last['logits'])))
    total=math.fsum(row_sums);positive=math.fsum(positives);negative=math.fsum(negatives);base=math.fsum(float(a)*float(b) for a,b in zip(contrast,first['y']));actual=math.fsum(float(a)*float(b) for a,b in zip(contrast,last['y']));gap_error=abs(base+total-actual)
    if max(state_error,logits_error,gap_error)>TOLERANCE:raise ValueError('Contrast native-state/logit/gap reconstruction exceeds .001')
    conservation=abs(total-math.fsum([positive,negative]))
    if conservation>1e-10*max(1.,abs(positive),abs(negative)):raise ValueError('Contrast signed contributions fail conservation')
    top=[v[3] for v in sorted(heap,key=lambda v:v[:3],reverse=True)];top_sum=math.fsum(v['pre_RMS_gap_contribution'] for v in top);before_gap=float(first['logits'][token_b]-first['logits'][token_a]);after_gap=float(last['logits'][token_b]-last['logits'][token_a])
    result={'schema':1,'method':'stored_last_ffn_gap_contrast_v1','before_trace':str(recs[0]['path']),'after_trace':str(recs[1]['path']),'frame_index':frame_index,'token_a':token_a,'token_b':token_b,'gap_orientation':'token_b minus token_a','frame':{k:v for k,v in recs[0]['frames'][frame_index].items() if k in ('prediction_step','phase','input_position','input_token_id')},'source_argmax_token_id':int(np.argmax(first['logits'])),'candidate_argmax_token_id':int(np.argmax(last['logits'])),'tensor':cert['down']['name'],'source':str(recs[0]['model']),'candidate':str(recs[1]['model']),
        'source_sha256':bindings[str(recs[0]['model'])]['sha256'],'candidate_sha256':bindings[str(recs[1]['model'])]['sha256'],'file_bindings':bindings,'provenance':provenance,'source_dtype':cert['down']['type'],'candidate_dtype':other['down']['type'],'unchanged_tensor_payloads_verified':untouched,'changed_numeric_coefficients':changed,'cells_scanned':cert['width']*hidden,'nonzero_gap_terms':nonzero,'top_absolute_cells':top,
        'positive_cell_sum':positive,'negative_cell_sum':negative,'stored_weight_gap_change':total,'top_cells_sum':top_sum,'unlisted_cells_sum':total-top_sum,'signed_conservation_error':conservation,'source_pre_RMS_gap':base,'predicted_pre_RMS_gap':base+total,'native_state_pre_RMS_gap':actual,'gap_prediction_error':gap_error,'down_reconstruction_max_abs':reconstruction,'state_prediction_max_abs':state_error,'full_vocabulary_prediction_max_abs':logits_error,
        'source_scaled_gap':before_gap,'candidate_scaled_gap':after_gap,'source_RMS_scale':first['scale'],'predicted_candidate_RMS_scale':predicted_scale,'weight_effect_at_source_scale':total*first['scale'],'RMS_scale_effect':(base+total)*(predicted_scale-first['scale']),'native_scaled_gap_change':after_gap-before_gap,
        'incoming_activation_and_residual_identical':True,'model_files_modified':False,'new_native_execution':False,'training_applied':False,'individual_cell_intervention_verified':False,'full_answer_correctness_verified':False,'scope':'One recorded shared-prefix frame, only last down changes. All stored cells conserve the pre-RMS pair-gap effect; top cells alone are not a safe edit or whole-answer cause. RMS scale is separate. Native snapshots/full vocabulary reconstructed, no new execution, solver, training or model change.'}
    verify=lambda:_verify(bindings,allowed)
    verify()
    if output is not None:
        result['recording_file']=str(Path(output).absolute());_publish(output,result,verify)
    return result
