"""Write a bounded circuit only into explicitly unused last-FFN channels.

Source bytes outside the selected zero cells, including every old coefficient,
remain identical. This writer does not fit weights or certify model behavior.
"""
from pathlib import Path
import hashlib,os
import numpy as np
from .reader import GGUF
from .last_ffn import sha
from .mixed_ffn import _HashSink
from .rewrite import _output_model
from .provenance import source_stat


def _ranges(model,old_hidden,gate,up,down):
    layers=model._meta_scalar('qwen2.block_count');width=model._meta_scalar('qwen2.embedding_length');hidden=model._meta_scalar('qwen2.feed_forward_length')
    if (model.version!=3 or model._meta_scalar('general.architecture')!='qwen2' or not model.validate()['complete']
        or model.size_bytes>4*1024**3 or any(type(v) is not int for v in (layers,width,hidden,old_hidden))
        or not 1<=layers<=128 or not 1<=width<=4096 or not 1<=old_hidden<hidden<=8192):
        raise ValueError('Bounded single dense Qwen2v3 with unused FFN channels required')
    if any(k.startswith('split.') for k in model.metadata_value_ranges()):raise ValueError('Shards unsupported')
    arrays=[np.asarray(v,dtype=np.float64) for v in (gate,up,down)]
    g,u,d=arrays
    if g.ndim!=2 or not 1<=g.shape[0]<=16 or g.shape[1]!=width or u.shape!=g.shape or d.shape!=(width,g.shape[0]) or old_hidden+g.shape[0]>hidden:
        raise ValueError('Use1..16new neurons with matching gate/up/down widths')
    if any(not np.isfinite(a).all() or np.max(np.abs(a),initial=0)>4096 for a in arrays):raise ValueError('Finite circuit coefficients bounded by4096 required')
    g=g.astype('<f2');u=u.astype('<f2');d=d.astype('<f4');patches=[]
    for part,values in (('gate',g),('up',u),('down',d)):
        t=model.tensor(f'blk.{layers-1}.ffn_{part}.weight')
        dims=[hidden,width] if part=='down' else [width,hidden];kind='F32' if part=='down' else 'F16'
        if t['dimensions']!=dims or t['type']!=kind:raise ValueError('Circuit needs F16gate/up and F32down with matching dense shape')
        if part=='down':
            for row in range(width):patches.append((t['file_offset']+(row*hidden+old_hidden)*4,values[row].tobytes()))
        else:patches.append((t['file_offset']+old_hidden*width*2,values.tobytes()))
    patches.sort()
    with model.path.open('rb') as file:
        end=0
        for position,blob in patches:
            if position<end or position+len(blob)>model.size_bytes:raise ValueError('Invalid circuit byte range')
            file.seek(position)
            if file.read(len(blob))!=bytes(len(blob)):raise ValueError('Selected circuit cells must all be positive zero before editing')
            end=position+len(blob)
    return patches,{'layers':layers,'width':width,'hidden':hidden,'old_hidden':old_hidden,'new_neurons':g.shape[0],
        'gate_F16_sha256':hashlib.sha256(g.tobytes()).hexdigest(),'up_F16_sha256':hashlib.sha256(u.tobytes()).hexdigest(),'down_F32_sha256':hashlib.sha256(d.tobytes()).hexdigest()}


def _write(model,patches,out):
    start=0
    for position,blob in patches:
        model.copy_bytes(out,start,position-start);out.write(blob);start=position+len(blob)
    model.copy_bytes(out,start,model.size_bytes-start)


def _verify_stream(model,patches,stream):
    stream.seek(0);start=0
    with model.path.open('rb') as original:
        for position,blob in patches+[(model.size_bytes,b'')]:
            left=position-start
            while left:
                n=min(left,1024**2)
                if stream.read(n)!=original.read(n):raise ValueError('A byte outside the declared new circuit changed')
                left-=n
            if stream.read(len(blob))!=blob or original.read(len(blob))!=bytes(len(blob)):raise ValueError('Circuit payload/source zeros changed')
            start=position+len(blob)
        if stream.read(1):raise ValueError('Output length changed')


def preview_swiglu_circuit(source,old_hidden,gate,up,down,*,source_sha256):
    return _patch(source,None,old_hidden,gate,up,down,source_sha256)


def export_swiglu_circuit(source,output,old_hidden,gate,up,down,*,source_sha256,expected_sha256,pre_publish=None):
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64:raise ValueError('Frozen whole-output SHA256 required')
    return _patch(source,output,old_hidden,gate,up,down,source_sha256,expected_sha256,pre_publish)


def _patch(source,output,old_hidden,gate,up,down,source_sha256,expected_sha256=None,pre_publish=None):
    source=Path(source).resolve(strict=True);stamp=source_stat(source);digest=sha(source)
    if digest!=source_sha256 or source_stat(source)!=stamp:raise ValueError('Source SHA/stat mismatch')
    with GGUF(source) as model:
        patches,info=_ranges(model,old_hidden,gate,up,down)
        if output is None:
            sink=_HashSink();_write(model,patches,sink);result_sha=sink.digest.hexdigest()
        else:
            with _output_model(output) as out:
                _write(model,patches,out);out.flush()
                with os.fdopen(os.dup(out.fileno()),'rb') as check:
                    _verify_stream(model,patches,check);check.seek(0);hasher=hashlib.sha256()
                    for chunk in iter(lambda:check.read(1024**2),b''):hasher.update(chunk)
                    result_sha=hasher.hexdigest()
                if result_sha!=expected_sha256:raise ValueError('Circuit differs from frozen whole-output preview')
                if pre_publish:pre_publish()
                if source_stat(source)!=stamp or sha(source)!=source_sha256 or source_stat(source)!=stamp:raise ValueError('Source changed during circuit export')
        if source_stat(source)!=stamp or sha(source)!=source_sha256 or source_stat(source)!=stamp:raise ValueError('Source changed during circuit write')
    return {'method':'bounded_new_last_SwiGLU_channels_v125','source':str(source),'source_sha256':digest,'sha256':result_sha,'bytes':source.stat().st_size,
        **info,'selected_coefficient_slots':3*info['new_neurons']*info['width'],'selected_payload_bytes':sum(len(b) for _,b in patches),
        'all_other_source_bytes_preserved':True,'new_model_written':output is not None,'native_behavior_verified':False}
