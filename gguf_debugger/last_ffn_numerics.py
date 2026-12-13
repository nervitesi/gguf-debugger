"""Read-only final-FFN reconstruction for real dense F16/F32 Qwen2/Llama."""
import math
from pathlib import Path

from .affine_response import _payload
from .fp_dense import products
from .output_inverse import _snapshot,dot
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events


def compare_last_ffn_numerics(trace_file,allowed,readout_rows=None,full_readout=False,engine='python'):
    if type(full_readout) is not bool or (full_readout and readout_rows is not None):
        raise ValueError('Choose selected readout rows or explicit full readout')
    first=_snapshot(trace_file,allowed,frame_index=0);source=first['model'];stamp=source_stat(source)
    with GGUF(source) as model:
        arch=model._meta_scalar('general.architecture')
        if arch not in ('llama','qwen2') or not model.validate()['complete']:raise ValueError('Use complete dense Llama/Qwen2')
        layers=model._meta_scalar(arch+'.block_count');width=model._meta_scalar(arch+'.embedding_length')
        hidden=model._meta_scalar(arch+'.feed_forward_length');eps=model._meta_scalar(arch+'.attention.layer_norm_rms_epsilon')
        if (type(layers) is not int or not 1<=layers<=128 or type(width) is not int or not 1<=width<=4096 or
            type(hidden) is not int or not 1<=hidden<=8192 or type(eps) not in (int,float) or not 1e-12<=eps<=1):
            raise ValueError('Unsupported bounded final-FFN geometry')
        last=layers-1;down=model.tensor(f'blk.{last}.ffn_down.weight')
        outputs=model.tensors(pattern='output*',limit=1000)['items'];by_name={t['name']:t for t in outputs}
        if set(by_name)-{'output.weight','output_norm.weight'}:raise ValueError('Final biases/scales are excluded')
        readout=by_name.get('output.weight') or model.tensor('token_embd.weight');norm=by_name.get('output_norm.weight')
        if (not norm or norm['type']!='F32' or norm['dimensions']!=[width] or
            down['dimensions']!=[hidden,width] or readout['dimensions'][0]!=width or readout['type'] not in ('F16','F32')):
            raise ValueError('Unsupported final-FFN/readout tensors')
        with source.open('rb') as f:
            import struct
            f.seek(norm['file_offset']);norm_values=list(struct.unpack('<'+str(width)+'f',f.read(width*4)))
    vocab=readout['dimensions'][1];length=1+len(first['run']['replay_token_ids']);events=list(iter_events(first['path'],max_scan_bytes=8*1024**2))
    points=[]
    for step in range(length):
        p=first if step==0 else _snapshot(trace_file,allowed,frame_index=step)
        if len(p['activation'])!=width or len(p['logits'])!=vocab:raise ValueError('Source/capture dimensions differ')
        def get(name,op,size):
            matched=[(i,e) for i,e in enumerate(events) if e.get('event')=='tensor' and e.get('name')==name and
                e.get('op')==op and e.get('phase')==p['frame']['phase'] and e.get('token_position_end_exclusive')==p['frame']['input_position']+1]
            if len(matched)!=1:raise ValueError('Missing/ambiguous final-FFN checkpoint: '+name)
            i,e=matched[0]
            if e.get('shape')!=[size,1,1,1]:raise ValueError('Use one selected last-layer token per prediction')
            v=_payload(p['path'],i,e,p['run'])
            if not all(math.isfinite(x) for x in v):raise ValueError('Nonfinite final-FFN activation')
            return e,v
        xe,x=get(f'ffn_swiglu-{last}','GLU',hidden);de,d=get(f'ffn_out-{last}','MUL_MAT',width)
        re,residual=get(f'ffn_inp-{last}','ADD',width);ye,y=get(f'l_out-{last}','ADD',width)
        def link(e,index,name,identity=None):
            matches=[s for s in e.get('sources',[]) if s.get('source_index')==index and s.get('name')==name]
            if len(matches)!=1 or (identity is not None and matches[0].get('tensor_id')!=identity):raise ValueError('Final-FFN graph dependency mismatch')
        link(de,0,down['name']);link(de,1,xe['name'],xe['tensor_id'])
        link(ye,0,de['name'],de['tensor_id']);link(ye,1,re['name'],re['tensor_id'])
        points.append({'snapshot':p,'x':x,'down':d,'residual':residual,'y':y})
    if full_readout:rows=None
    elif readout_rows is None:
        rows=sorted({t for p in points for t in sorted(range(vocab),key=p['snapshot']['logits'].__getitem__,reverse=True)[:8]})
    else:
        if (not isinstance(readout_rows,list) or not 1<=len(readout_rows)<=4096 or
            any(type(row) is not int or not 0<=row<vocab for row in readout_rows)):raise ValueError('Use1..4096 selected readout rows')
        rows=sorted(set(readout_rows))
        if len(rows)!=len(readout_rows):raise ValueError('Readout rows must be unique')
    down_results,down_io=products(source,down,[p['x'] for p in points],engine=engine)
    actual_h=[p['snapshot']['activation'] for p in points];reconstructed_h=[];checkpoint=[]
    for p,d in zip(points,down_results):
        y=[a+b for a,b in zip(p['residual'],d)];scale=1/math.sqrt(dot(y,y)/width+eps)
        h=[a*b*scale for a,b in zip(y,norm_values)];reconstructed_h.append(h)
        checkpoint.append({'frame_index':p['snapshot']['frame_index'],'phase':p['snapshot']['frame']['phase'],
            'down_max_abs':max(abs(a-b) for a,b in zip(d,p['down'])),
            'residual_max_abs':max(abs(a-b-c) for a,b,c in zip(p['y'],p['residual'],p['down'])),
            'normalization_max_abs':max(abs(a-b) for a,b in zip(h,p['snapshot']['activation']))})
    # Compare both actual final activations and the fully reconstructed path in
    # one streaming pass through readout weights. No complete matrix residency.
    output,readout_io=products(source,readout,actual_h+reconstructed_h,rows=rows,engine=engine)
    indices=range(vocab) if rows is None else rows
    for i,(p,c) in enumerate(zip(points,checkpoint)):
        native=[p['snapshot']['logits'][t] for t in indices]
        c['readout_from_actual_activation_max_abs']=max(abs(a-b) for a,b in zip(output[i],native))
        c['full_path_logits_max_abs']=max(abs(a-b) for a,b in zip(output[len(points)+i],native))
        c['native_argmax']=max(range(vocab),key=p['snapshot']['logits'].__getitem__)
        c['readout_argmax_on_evaluated_rows']=indices[max(range(len(indices)),key=output[i].__getitem__)]
    for p in points:
        for file,expected in p['snapshot']['stats'].items():
            if source_stat(Path(file))!=expected:raise ValueError('Numeric snapshot changed during reconstruction')
    if source_stat(source)!=stamp:raise ValueError('Numeric source changed')
    return {'schema':1,'trace_file':str(first['path']),'source':str(source),'source_stat':stamp,'architecture':arch,
        'last_layer':last,'width':width,'hidden':hidden,'vocab':vocab,'down_tensor':down,'readout_tensor':readout,
        'readout_tied_to_embedding':readout['name']=='token_embd.weight','full_vocabulary_checked':full_readout,
        'readout_rows_evaluated':len(indices),'checkpoints':checkpoint,'down_io':down_io,'readout_io':readout_io,
        'nominal_reconstruction_within_0_001':all(max(c[k] for k in ('down_max_abs','residual_max_abs','normalization_max_abs','readout_from_actual_activation_max_abs','full_path_logits_max_abs'))<=.001 for c in checkpoint),
        'weights_modified':False,'training_applied':False,'model_execution_started':False,
        'scope':'Recorded last-FFN path only. Nominal real arithmetic, not native kernel emulation or an interval-wide rounding certificate. Selected rows do not certify omitted vocabulary logits.'}
