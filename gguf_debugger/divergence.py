"""Locate the first divergent captured activation and dense matrix rows.

A healthy activation reference is required. No reference weight payload is read.
This localizes observed divergence, not an original cause outside the selected
capture or a repair inferred from the final answer alone.
"""
import hashlib
import math
from pathlib import Path
import struct

from .logits import _read_index, MATCHED_CONFIG, _config_value
from .provenance import source_stat
from .traces import iter_events, _read_activation

FORMATS={'f32':'f','f16':'e','bf16':'H','i32':'i','i64':'q'}


def _load(file,allowed):
    path=allowed(file)
    if path.stat().st_size>8*1024**2:raise ValueError('Localization trace exceeds8MiB')
    events=list(iter_events(path,max_scan_bytes=8*1024**2))
    if not events or events[0].get('event')!='run':raise ValueError('Missing native run')
    run=events[0];vocab=run.get('tokenizer',{}).get('vocab_size')
    if (len(run.get('source_files',[]))!=1 or run.get('interactive') or run.get('adapter_files') or
            not run.get('tracing_enabled') or run.get('gate_key_execution') or run.get('compact_path_execution') or
            type(vocab) is not int or not 2<=vocab<=262144 or
            any(e.get('event') in ('debug_edit','debug_modify') for e in events)):
        raise ValueError('Use finite unedited passive single-source fixed-input native captures')
    source=allowed(run['source_files'][0]['path'])
    if source_stat(source)!=run['source_files'][0].get('stat'):raise ValueError('Localization source changed or lacks identity')
    data=allowed(str(path)+'.data.bin');logits=allowed(str(path)+'.logits.bin')
    if data.stat().st_size>16*1024**2 or logits.stat().st_size>64*1024**2:
        raise ValueError('Localization sidecar byte limit exceeded')
    path,run,predictions,_,tokenizer=_read_index(path)
    if source_stat(source)!=run['source_files'][0]['stat']:
        raise ValueError('Localization source changed during directory inspection')
    tensors=[(index,e) for index,e in enumerate(events) if e.get('event')=='tensor']
    if not tensors or len(tensors)>4096:raise ValueError('Use1..4096 captured tensor events')
    return {'path':path,'run':run,'tensors':tensors,'predictions':predictions,'tokenizer':tokenizer,
            'stats':{str(p):source_stat(p) for p in (path,data,logits,source)},'files':[path,data,logits]}


def _payload(snapshot,index,event):
    shape=event.get('shape',[]);dtype=event.get('dtype')
    if (event.get('run_id')!=snapshot['run']['run_id'] or dtype not in FORMATS or
            len(shape)!=4 or any(type(x) is not int or x<=0 for x in shape) or
            event.get('capture_partial') or event.get('capture_layout')!='ggml_logical_axis_0_fastest'):
        raise ValueError('First-divergence evidence requires complete supported logical captures')
    count=math.prod(shape);size=count*struct.calcsize(FORMATS[dtype])
    if size!=event.get('captured_bytes') or not 0<size<=4*1024**2:
        raise ValueError('Incomplete or oversized localization tensor payload')
    info=_read_activation(snapshot['path'],index,event,snapshot['run']['tensor_data_byte_order'],0,0)
    with Path(info['data_file']).open('rb') as f:f.seek(info['file_offset']);raw=f.read(size)
    if len(raw)!=size:raise ValueError('Truncated localization payload')
    endian='<' if snapshot['run']['tensor_data_byte_order']=='little' else '>'
    values=[x[0] for x in struct.iter_unpack(endian+FORMATS[dtype],raw)]
    if dtype=='bf16':values=[struct.unpack('<f',struct.pack('<I',x<<16))[0] for x in values]
    if not all(math.isfinite(x) for x in values):raise ValueError('Nonfinite localization activation')
    return raw,values


def locate_divergence(reference_file,candidate_file,allowed,tolerance=1e-6,max_rows=4):
    if not math.isfinite(tolerance) or not 0<=tolerance<=.01 or type(max_rows) is not int or not 1<=max_rows<=4:
        raise ValueError('Use tolerance0..0.01 and1..4 output rows')
    reference,candidate=(_load(file,allowed) for file in (reference_file,candidate_file))
    a,b=reference['run'],candidate['run']
    if (reference['tokenizer']!=candidate['tokenizer'] or
            any(_config_value(a,k)!=_config_value(b,k) for k in MATCHED_CONFIG) or
            any(a.get(k)!=b.get(k) for k in ('prompt_token_ids','replay_token_ids','sampling'))):
        raise ValueError('Localization requires matched runtime configuration and fixed token inputs')
    if reference['predictions']!=candidate['predictions'] or len(reference['tensors'])!=len(candidate['tensors']):
        raise ValueError('Prediction/tensor capture sequences differ')
    keys=('graph_epoch','phase','name','op','dtype','shape','capture_layout','captured_bytes','capture_partial')
    for (_,x),(_,y) in zip(reference['tensors'],candidate['tensors']):
        if any(x.get(k)!=y.get(k) for k in keys):raise ValueError('Tensor event alignment differs')
    first=None;prefix=0;bitwise_prefix=0;read_bytes=0;history=[{},{}]
    for (ai,x),(bi,y) in zip(reference['tensors'],candidate['tensors']):
        ra,va=_payload(reference,ai,x);rb,vb=_payload(candidate,bi,y)
        read_bytes+=len(ra)
        if read_bytes>16*1024**2:raise ValueError('Localization prefix exceeds16MiB per run')
        delta=max(abs(u-v) for u,v in zip(va,vb))
        if delta>tolerance:
            first={'reference_trace_index':ai,'candidate_trace_index':bi,'name':x.get('name'),
                   'op':x.get('op'),'shape':x['shape'],'dtype':x['dtype'],'graph_epoch':x.get('graph_epoch'),
                   'phase':x.get('phase'),'layer':x.get('layer'),'max_abs':delta,
                   'matrix_localization':{'eligible_for_scalar_repair':False,'reason':'First observed divergence is not a supported dense weight product'}}
            sources=x.get('sources',[]);other_sources=y.get('sources',[])
            if x.get('op')=='MUL_MAT' and x['dtype']=='f32' and x['shape'][2:]==[1,1] and len(sources)>=2 and len(other_sources)>=2:
                weight,input_meta=sources[:2];weight_b,input_b=other_sources[:2]
                wshape=weight.get('shape',[])
                if (weight.get('op')==weight_b.get('op')=='NONE' and weight.get('dtype')==weight_b.get('dtype')=='f32' and weight.get('name')==weight_b.get('name') and
                        wshape==weight_b.get('shape') and len(wshape)==4 and wshape[2:]==[1,1] and wshape[1]==x['shape'][0] and
                        input_meta.get('shape')==input_b.get('shape')==[wshape[0],x['shape'][1],1,1] and
                        input_meta.get('name')==input_b.get('name')):
                    first['matrix_localization']={'eligible_for_scalar_repair':False,'weight_tensor':weight['name'],
                        'input_tensor':input_meta.get('name'),'reason':'Complete captured matrix input is missing'}
                    found=[h.get((e.get('graph_epoch'),src.get('tensor_id'))) for h,e,src in zip(history,(x,y),(input_meta,input_b))]
                    if all(found) and all(item[1].get('dtype')=='f32' and item[1].get('shape')==input_meta['shape'] for item in found):
                        inputs=[_payload(s,*item) for s,item in zip((reference,candidate),found)]
                        equal=inputs[0][1]==inputs[1][1]
                        first['matrix_localization'].update(input_values_equal=equal,input_bitwise_equal=inputs[0][0]==inputs[1][0],
                            input_max_abs=max(abs(u-v) for u,v in zip(inputs[0][1],inputs[1][1])))
                        if equal:
                            channels,tokens,_,_=x['shape']
                            if channels>2000000 or tokens>131072:raise ValueError('Matrix output exceeds localization row bound')
                            changes=[];changed_count=0
                            for channel in range(channels):
                                affected=[t for t in range(tokens) if abs(va[t*channels+channel]-vb[t*channels+channel])>tolerance]
                                if not affected:continue
                                changed_count+=1
                                maximum=max(abs(va[t*channels+channel]-vb[t*channels+channel]) for t in affected)
                                if len(changes)==max_rows and maximum<=changes[-1]['max_abs']:continue
                                changes.append({'output_channel':channel,'changed_token_rows':affected[:16],
                                    'changed_token_count':len(affected),
                                    'max_abs':maximum,
                                    'token_values':[{'token_row':t,'reference_output':va[t*channels+channel],
                                                     'candidate_output':vb[t*channels+channel]} for t in range(min(tokens,16))]})
                                changes.sort(key=lambda row:(-row['max_abs'],row['output_channel']));changes=changes[:max_rows]
                            first['matrix_localization'].update({'eligible_for_scalar_repair':True,'reason':None,
                                'changed_output_row_count':changed_count,'rows':changes,
                                'rows_truncated':changed_count>max_rows,'token_rows_truncated':tokens>16})
            break
        prefix+=1;bitwise_prefix+=ra==rb
        for h,index,event in zip(history,(ai,bi),(x,y)):
            h[(event.get('graph_epoch'),event.get('tensor_id'))]=(index,event)
    for snapshot in (reference,candidate):
        for file,stamp in snapshot['stats'].items():
            if source_stat(Path(file))!=stamp:raise ValueError('Localization input changed during comparison')
    return {'status':'first_observed_divergence' if first else 'no_observed_divergence',
            'reference_trace':str(reference['path']),'candidate_trace':str(candidate['path']),
            'matching_prefix_tensors':prefix,'bitwise_equal_prefix_tensors':bitwise_prefix,
            'prefix_bytes_compared_per_run':read_bytes,'captured_tensor_count':len(reference['tensors']),
            'tolerance':tolerance,'first_divergence':first,
            'reference_activation_required':True,'reference_weight_payload_bytes_read':0,'model_processes':0,
            'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for s in (reference,candidate) for p in s['files']},
            'scope':'First divergence within aligned complete captured checkpoints. Uncaptured nodes, semantic correctness and original root cause are not established. Healthy activation reference required.'}
