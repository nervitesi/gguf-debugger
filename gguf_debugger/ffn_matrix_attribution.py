"""Stored last-FFN model comparison from ONE source-bound passive recording.

No fit, inference, model write or assumption that the supplied replay is a
natural answer of either compared model. Last-down-only isolation is verified.
Private cache contains immutable model bytes/proofs only, never query results.
"""
from collections import OrderedDict
import json
import math
from pathlib import Path
import threading
from .ffn_contrast import _bindings,_verify,_unchanged,_publish
from .float_ffn import _layout,_numpy
from .half_ffn import _recording,_trajectory,_batches
from .provenance import source_stat

_MAX_CACHE_BYTES=96*1024**2
_MAX_CACHE_ENTRIES=4
_MODEL_PROOFS=OrderedDict()
_CACHE_LOCK=threading.RLock()
_CACHE_BYTES=0


def _clear_model_proofs():
    global _CACHE_BYTES
    with _CACHE_LOCK:_MODEL_PROOFS.clear();_CACHE_BYTES=0


def _cache_info():
    with _CACHE_LOCK:return {'entries':len(_MODEL_PROOFS),'payload_bytes':_CACHE_BYTES,'max_entries':_MAX_CACHE_ENTRIES,'max_payload_bytes':_MAX_CACHE_BYTES}


def _get(key):
    with _CACHE_LOCK:
        entry=_MODEL_PROOFS.get(key)
        if entry is not None:_MODEL_PROOFS.move_to_end(key)
        return entry


def _put(key,entry):
    global _CACHE_BYTES
    size=len(entry[0])+sum(len(v) for v in entry[1])+len(entry[2])
    with _CACHE_LOCK:
        if size>_MAX_CACHE_BYTES or _MAX_CACHE_ENTRIES<1:return False
        previous=_MODEL_PROOFS.pop(key,None)
        if previous is not None:_CACHE_BYTES-=len(previous[0])+sum(len(v) for v in previous[1])+len(previous[2])
        while _MODEL_PROOFS and (len(_MODEL_PROOFS)>=_MAX_CACHE_ENTRIES or _CACHE_BYTES+size>_MAX_CACHE_BYTES):
            _,old=_MODEL_PROOFS.popitem(last=False);_CACHE_BYTES-=len(old[0])+sum(len(v) for v in old[1])+len(old[2])
        _MODEL_PROOFS[key]=entry;_CACHE_BYTES+=size;return True


def _raw(path,tensor):
    with path.open('rb') as f:f.seek(tensor['file_offset']);blob=f.read(tensor['nbytes'])
    if len(blob)!=tensor['nbytes']:raise ValueError('Truncated stored matrix payload')
    return blob


def _aliases(aliases,sizes,allowed):
    for original,resolved,sidecar in aliases:
        if sidecar and Path(original).is_symlink():raise ValueError('Attribution sidecar cannot be a symlink')
        if str(allowed(original))!=resolved:raise ValueError('Attribution input resolution changed')
    for file,size in sizes.items():
        if allowed(file).stat().st_size!=size:raise ValueError('Attribution input size changed')


def _build_models(paths,np):
    layouts={};raws=[];normal=None;reference=paths[0];unchanged={}
    for path in paths:
        cert,norm=_layout(path,np)
        if layouts:
            first=layouts[str(reference)]
            if any(cert[k]!=first[k] for k in ('architecture','layers','width','hidden','vocab','epsilon')):raise ValueError('Attribution model geometry differs')
            unchanged[str(path)]=_unchanged(reference,path,first['down']['name'])
        else:normal=_raw(path,cert['norm'])
        layouts[str(path)]=cert;blob=_raw(path,cert['down']);values=np.frombuffer(blob,dtype='<f2' if cert['down']['type']=='F16' else '<f4')
        if not np.isfinite(values).all() or float(np.max(np.abs(values)))>1e6:raise ValueError('Invalid bounded stored down coefficients')
        raws.append(blob)
    metadata=json.dumps({'paths':[str(p) for p in paths],'layouts':layouts,'unchanged_payload_counts':unchanged},allow_nan=False,separators=(',',':')).encode()
    return metadata,tuple(raws),normal


def compare_ffn_matrices(before_model_file,after_model_file,query_trace_file,frame_index,
        token_a,token_b,allowed,top_k=24,output=None,reuse_verified_models=True):
    """Conserved b-minus-a attribution, with a separate common-RMS term."""
    if type(frame_index) is not int or not 0<=frame_index<16 or type(top_k) is not int or not 1<=top_k<=64:raise ValueError('Use frame0..15 and top_k1..64')
    if any(type(t) is not int or not 0<=t<262144 for t in (token_a,token_b)) or token_a==token_b:raise ValueError('Use two distinct bounded integer token IDs')
    if type(reuse_verified_models) is not bool:raise ValueError('reuse_verified_models must be a bool')
    for path in (before_model_file,after_model_file,query_trace_file):
        if not isinstance(path,(str,Path)) or not str(path) or len(str(path))>4096:raise ValueError('Provide bounded model and query paths')
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):raise FileExistsError('Use a new matrix attribution report path')
    np=_numpy();before=allowed(before_model_file);after=allowed(after_model_file);rec=_recording(query_trace_file,allowed);reference=rec['model']
    paths=[reference,*sorted({before,after}-{reference},key=str)]
    if any(not p.is_file() or p.stat().st_size>4*1024**3 for p in paths):raise ValueError('Use model files no larger than4GiB')
    aliases=[(str(before_model_file),str(before),False),(str(after_model_file),str(after),False),(str(query_trace_file),str(rec['path']),False),(rec['run']['source_files'][0]['path'],str(reference),False)]
    aliases.extend((str(rec['path'])+suffix,str(file),True) for suffix,file in zip(('.data.bin','.logits.bin'),rec['files'][1:]))
    sizes={str(p):p.stat().st_size for p in [*paths,*rec['files']]};_aliases(aliases,sizes,allowed)
    bindings=_bindings([*paths,*rec['files']]);key=tuple((str(p),json.dumps(bindings[str(p)],sort_keys=True),sizes[str(p)]) for p in paths)+(_build_models,_layout,_unchanged,_raw)
    cached=_get(key) if reuse_verified_models else None;hit=cached is not None;stored=False
    if cached is None:
        cached=_build_models(paths,np)
        # Hashes were taken before reads; ctime/inode checks catch intervening
        # mutation, including a writer restoring mtime. Final hashes are fresh.
        if any(source_stat(p)!=bindings[str(p)]['stat'] for p in paths):raise ValueError('Models changed during isolation proof')
        if reuse_verified_models:stored=_put(key,cached)
    metadata=json.loads(cached[0]);layouts=metadata['layouts'];cert=layouts[str(reference)]
    if max(token_a,token_b)>=cert['vocab'] or rec['run']['tokenizer'].get('vocab_size')!=cert['vocab']:raise ValueError('Attribution token/tokenizer outside model vocabulary')
    if frame_index>=len(rec['frames']):raise ValueError('Attribution frame outside recording')
    if any(type(t) is not int or not 0<=t<cert['vocab'] for t in rec['run']['prompt_token_ids']+rec['run']['replay_token_ids']):raise ValueError('Invalid recorded input token IDs')
    points,provenance,_,_=_trajectory({'trace_file':str(rec['path']),'role':'preserve'},reference,cert,np.frombuffer(cached[2],dtype='<f4').astype(float),allowed,np);point=points[frame_index]
    if any(source_stat(p)!=bindings[str(p)]['stat'] for p in [*paths,*rec['files']]):raise ValueError('Attribution inputs changed while reading query')
    norm=np.frombuffer(cached[2],dtype='<f4').astype(float);views={path:np.frombuffer(raw,dtype='<f2' if layouts[path]['down']['type']=='F16' else '<f4').reshape(cert['width'],cert['hidden']) for path,raw in zip(metadata['paths'],cached[1])}
    head=cert['readout'];size=2 if head['type']=='F16' else 4
    with reference.open('rb') as f:
        readout=[]
        for token in (token_a,token_b):
            f.seek(head['file_offset']+token*cert['width']*size);row=np.frombuffer(f.read(cert['width']*size),dtype='<f2' if size==2 else '<f4').astype(float)
            if len(row)!=cert['width'] or not np.isfinite(row).all():raise ValueError('Invalid selected readout row')
            readout.append(row)
    contrast=(readout[1]-readout[0])*norm;x=point['x'];width=cert['width'];hidden=cert['hidden']
    contributions=np.zeros(hidden);column_l2=np.zeros(hidden);peak=np.zeros(hidden);peak_row=np.zeros(hidden,dtype=int);peak_before=np.zeros(hidden);peak_after=np.zeros(hidden)
    da=np.zeros(width);db=np.zeros(width);dy=np.zeros(width);reference_down=np.zeros(width);changed=0
    for start in range(0,width,32):
        stop=min(width,start+32);wr=views[str(reference)][start:stop].astype(float);wa=views[str(before)][start:stop].astype(float);wb=views[str(after)][start:stop].astype(float);delta=wb-wa
        reference_down[start:stop]=wr@x;da[start:stop]=(wa-wr)@x;db[start:stop]=(wb-wr)@x;dy[start:stop]=delta@x
        terms=contrast[start:stop,None]*delta*x[None,:]
        if not np.isfinite(terms).all():raise ValueError('Nonfinite attribution terms')
        contributions+=np.sum(terms,axis=0);column_l2+=np.sum(delta*delta,axis=0);changed+=int(np.count_nonzero(delta))
        index=np.argmax(np.abs(terms),axis=0);selected=terms[index,np.arange(hidden)];update=np.abs(selected)>np.abs(peak)
        peak[update]=selected[update];peak_row[update]=start+index[update];peak_before[update]=wa[index[update],np.flatnonzero(update)];peak_after[update]=wb[index[update],np.flatnonzero(update)]
    down_error=float(np.max(np.abs(reference_down-point['down'])))
    if down_error>.001:raise ValueError('Reference native down reconstruction exceeds .001')
    ya=point['y']+da;yb=point['y']+db;scales=[float(1/np.sqrt(np.mean(y*y)+cert['epsilon'])) for y in (ya,yb)]
    hs=[point['h'],ya*norm*scales[0],yb*norm*scales[1]]
    predictions=None
    for _,rows,_ in _batches(reference,head,hs):predictions=np.asarray(rows,dtype=float)
    reference_error=float(np.max(np.abs(predictions[0]-point['logits'])))
    if reference_error>.001:raise ValueError('Full reference native logits reconstruction exceeds .001')
    total=math.fsum(float(v) for v in contributions);positive=math.fsum(float(v) for v in contributions if v>0);negative=math.fsum(float(v) for v in contributions if v<0)
    gap_a=math.fsum(float(v)*float(y) for v,y in zip(contrast,ya));gap_b=math.fsum(float(v)*float(y) for v,y in zip(contrast,yb));direct=math.fsum(float(v)*float(y) for v,y in zip(contrast,dy))
    conservation=max(abs(total-direct),abs((gap_b-gap_a)-total),abs(total-positive-negative));threshold=1e-10*max(1.,abs(positive)+abs(negative),abs(gap_a),abs(gap_b))
    if conservation>threshold:raise ValueError('Neuron attribution fails pre-RMS gap conservation')
    gaps=[float(predictions[i,token_b]-predictions[i,token_a]) for i in (1,2)];weight_effect=total*scales[0];rms_effect=gap_b*(scales[1]-scales[0]);scaled_error=abs(weight_effect+rms_effect-(gaps[1]-gaps[0]))
    if scaled_error>1e-9*max(1.,abs(weight_effect),abs(rms_effect),abs(gaps[0]),abs(gaps[1])):raise ValueError('Weight/RMS attribution fails scaled gap conservation')
    top=[]
    for column in np.argsort(-np.abs(contributions),kind='stable')[:top_k]:
        col=int(column);value=float(contributions[col])
        if value==0:continue
        row=int(peak_row[col]);cell={'row':row,'column':col,'before_weight':float(peak_before[col]),'after_weight':float(peak_after[col]),'delta_weight':float(peak_after[col]-peak_before[col]),'activation':float(x[col]),'readout_contrast':float(contrast[row]),'pre_RMS_pair_contribution':float(peak[col])}
        for name,model in (('before',before),('after',after)):
            tensor=layouts[str(model)]['down'];cell[name+'_byte_offset']=tensor['file_offset']+(row*hidden+col)*(2 if tensor['type']=='F16' else 4)
        top.append({'column':col,'activation':float(x[col]),'delta_weight_column_L2':float(np.sqrt(column_l2[col])),'pre_RMS_pair_contribution':value,'at_before_RMS_scale':value*scales[0],'largest_absolute_cell_in_column':cell})
    top_sum=math.fsum(v['pre_RMS_pair_contribution'] for v in top)
    result={'schema':1,'method':'one_query_stored_last_FFN_matrix_attribution_v1','before_model':str(before),'after_model':str(after),'reference_model':str(reference),'query_trace_file':str(rec['path']),'frame_index':frame_index,'frame':{k:v for k,v in rec['frames'][frame_index].items() if k in ('prediction_step','phase','input_position','input_token_id')},'token_a':token_a,'token_b':token_b,'gap_orientation':'token_b minus token_a','tensor':cert['down']['name'],'width':width,'hidden':hidden,'before_dtype':layouts[str(before)]['down']['type'],'after_dtype':layouts[str(after)]['down']['type'],'file_bindings':bindings,'query_provenance':provenance,'unchanged_non_down_payloads_per_other_model_verified':metadata['unchanged_payload_counts'],
        'model_verification_cache':{'hit':hit,'recomputed_this_call':not hit,'stored_this_call':stored,'reuse_requested':reuse_verified_models,**_cache_info()},'query_results_cached':False,'all_stored_coefficients_scanned':width*hidden,'changed_numeric_coefficients':changed,'changed_columns':int(np.count_nonzero(column_l2)),'nonzero_neuron_contributions':int(np.count_nonzero(contributions)),
        'top_absolute_neurons':top,'positive_neuron_sum':positive,'negative_neuron_sum':negative,'stored_weight_pre_RMS_gap_change':total,'top_neurons_sum':top_sum,'unlisted_neurons_sum':total-top_sum,'signed_conservation_error':conservation,'before_pre_RMS_gap':gap_a,'after_pre_RMS_gap':gap_b,'before_RMS_scale':scales[0],'after_RMS_scale':scales[1],'weight_effect_at_before_RMS_scale':weight_effect,'RMS_scale_effect':rms_effect,'predicted_scaled_gap_change':gaps[1]-gaps[0],'scaled_conservation_error':scaled_error,'reference_down_reconstruction_max_abs':down_error,'full_reference_native_logits_max_abs':reference_error,
        'before':{'predicted_token_pair_gap':gaps[0],'predicted_argmax_token_id':int(np.argmax(predictions[1])),'sha256':bindings[str(before)]['sha256']},'after':{'predicted_token_pair_gap':gaps[1],'predicted_argmax_token_id':int(np.argmax(predictions[2])),'sha256':bindings[str(after)]['sha256']},'reference':{'native_argmax_token_id':int(np.argmax(point['logits'])),'native_token_pair_gap':float(point['logits'][token_b]-point['logits'][token_a]),'sha256':bindings[str(reference)]['sha256']},
        'last_down_only_isolation_verified':True,'stored_rounding_included':True,'native_reference_frame_verified':True,'native_before_after_execution_verified':False,'natural_before_after_generation_verified':False,'individual_cell_or_neuron_intervention_verified':False,'full_answer_correctness_verified':False,'new_weight_plan':False,'model_files_modified':False,'new_native_execution':False,'training_applied':False,
        'scope':'Nominal actual stored-weight comparison at ONE recorded input prefix. Reference graph/down/full vocabulary verified; other models share all non-down payloads and metadata. Before/after predictions can be counterfactual after greedy divergence. No candidate native execution, independent neuron intervention, safe weight-edit recommendation or full-answer proof. Neuron effects use before RMS scale; joint RMS change is separate.'}
    def final_verify():
        _aliases(aliases,sizes,allowed);_verify(bindings,allowed);_aliases(aliases,sizes,allowed)
        if any(source_stat(allowed(file))!=identity['stat'] for file,identity in bindings.items()):raise ValueError('Attribution input changed during final verification')
    if output is not None:
        result['recording_file']=str(Path(output).absolute());_publish(output,result,final_verify)
    else:final_verify()
    return result
