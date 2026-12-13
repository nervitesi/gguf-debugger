"""Append zero SwiGLU channels to every dense Qwen2 FFN, preserving old bits.

The pinned Qwen2 loader uses one common FFN width. This is an architecture
compatibility control, not a learned correction or a smaller/faster model.
"""
from pathlib import Path
import os
import struct
from .reader import GGUF
from .rewrite import _align, _output_model, _write_zeros
from .mixed_ffn import _HashSink
from .last_ffn import sha
from .provenance import source_stat


def _layout(model, channels):
    if type(channels) is not int or channels < 32 or channels > 256 or channels % 32:
        raise ValueError('Append32..256channels in multiples of32')
    ranges=model.metadata_value_ranges(); key='qwen2.feed_forward_length'
    layers=model._meta_scalar('qwen2.block_count'); width=model._meta_scalar('qwen2.embedding_length')
    hidden=model._meta_scalar(key)
    if (model.version!=3 or model._meta_scalar('general.architecture')!='qwen2'
            or not model.validate()['complete'] or model.size_bytes>4*1024**3
            or any(k.startswith('split.') for k in ranges)
            or ranges.get(key,(None,))[0]!=4
            or any(type(v) is not int for v in (layers,width,hidden))
            or not 1<=layers<=128 or not 1<=width<=4096 or not 1<=hidden<=8192-channels):
        raise ValueError('Use bounded single dense Qwen2v3 with scalarUINT32 FFN width')
    entries=[]
    for offset in range(0,model.tensor_count,200):entries+=model.tensors(offset=offset,limit=200)['items']
    targets={f'blk.{i}.ffn_{part}.weight':part for i in range(layers) for part in ('gate','up','down')}
    if not targets.keys()<=set(t['name'] for t in entries):raise ValueError('Missing dense FFN matrices')
    for t in entries:
        name=t['name']
        if any(token in name for token in ('.ffn_gate.','.ffn_up.','.ffn_down.')) and name not in targets:
            raise ValueError('FFN auxiliary/bias/expert tensors are not supported')
        if name in targets:
            dims=[hidden,width] if targets[name]=='down' else [width,hidden]
            if t['type'] not in ('F16','F32') or t['dimensions']!=dims:
                raise ValueError('Require matching F16/F32 dense FFN matrices')
    position=0; directory=[]
    for t in entries:
        part=targets.get(t['name']); dims=list(t['dimensions']); size=t['nbytes']
        if part:
            dims[0 if part=='down' else 1]+=channels
            size+=channels*width*(2 if t['type']=='F16' else 4)
        offset=_align(position,model.alignment);directory.append((t,part,dims,offset,size));position=offset+size
    if position+model.data_offset>5*1024**3:raise ValueError('Expanded output exceeds5GiB')
    return {'layers':layers,'width':width,'hidden':hidden,'new_hidden':hidden+channels,
            'channels':channels,'key_range':ranges[key],'directory':directory}


def _write(model,layout,out):
    kind,start,end=layout['key_range'];assert kind==4 and end-start==4
    model.copy_bytes(out,0,start);out.write(struct.pack('<I',layout['new_hidden']))
    model.copy_bytes(out,end,model.metadata_end-end)
    for t,part,dims,offset,size in layout['directory']:
        encoded=t['name'].encode();out.write(struct.pack('<Q',len(encoded)));out.write(encoded)
        out.write(struct.pack('<I'+str(len(dims))+'QIQ',len(dims),*dims,t['type_id'],offset))
    data_start=_align(out.tell(),model.alignment);_write_zeros(out,data_start-out.tell())
    for t,part,dims,offset,size in layout['directory']:
        _write_zeros(out,data_start+offset-out.tell())
        if part=='down':
            element=2 if t['type']=='F16' else 4; row_bytes=layout['hidden']*element
            for row in range(layout['width']):
                model.copy_bytes(out,t['file_offset']+row*row_bytes,row_bytes)
                _write_zeros(out,layout['channels']*element)
        else:
            model.copy_bytes(out,t['file_offset'],t['nbytes'])
            if part:_write_zeros(out,size-t['nbytes'])
    return data_start


def _verify_stream(model,layout,stream,data_start):
    # Verify every retained coefficient before publication, including bytewise
    # signed zero/NaN payload preservation. Appended channels are positive zero.
    stream.seek(0)
    with model.path.open('rb') as old:
        start,end=layout['key_range'][1:]
        if stream.read(start)!=old.read(start):raise ValueError('Header metadata changed')
        if stream.read(4)!=struct.pack('<I',layout['new_hidden']):raise ValueError('FFN width not written')
        old.seek(end)
        if stream.read(model.metadata_end-end)!=old.read(model.metadata_end-end):raise ValueError('Other metadata changed')
        for t,part,dims,offset,size in layout['directory']:
            stream.seek(data_start+offset);old.seek(t['file_offset'])
            if part=='down':
                element=2 if t['type']=='F16' else 4;row_bytes=layout['hidden']*element;extra=layout['channels']*element
                for _ in range(layout['width']):
                    if stream.read(row_bytes)!=old.read(row_bytes) or stream.read(extra)!=bytes(extra):
                        raise ValueError('Old down coefficients or appended zeros differ')
            else:
                remaining=t['nbytes']
                while remaining:
                    count=min(remaining,1024**2)
                    if stream.read(count)!=old.read(count):raise ValueError('Retained payload differs')
                    remaining-=count
                if part and stream.read(size-t['nbytes'])!=bytes(size-t['nbytes']):raise ValueError('New gate/up coefficients not zero')


def preview_zero_ffn_expansion(source,channels=32):
    return _expand(source,None,channels)


def export_zero_ffn_expansion(source,output,channels=32,*,expected_sha256,pre_publish=None):
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64:
        raise ValueError('Provide the frozen whole-output SHA256 preview')
    return _expand(source,output,channels,expected_sha256,pre_publish)


def _expand(source,output,channels,expected_sha256=None,pre_publish=None):
    source=Path(source).resolve(strict=True);stamp=source_stat(source);source_sha=sha(source)
    if source_stat(source)!=stamp:raise ValueError('Source changed before FFN expansion')
    with GGUF(source) as model:
        layout=_layout(model,channels)
        if output is None:
            sink=_HashSink();_write(model,layout,sink);digest=sink.digest.hexdigest();size=sink.tell()
        else:
            with _output_model(output) as out:
                data_start=_write(model,layout,out);out.flush()
                with os.fdopen(os.dup(out.fileno()),'rb') as check:
                    _verify_stream(model,layout,check,data_start)
                    check.seek(0);import hashlib
                    h=hashlib.sha256()
                    for chunk in iter(lambda:check.read(1024**2),b''):h.update(chunk)
                    digest=h.hexdigest()
                size=out.tell()
                if digest!=expected_sha256:raise ValueError('Expanded output differs from frozen preview')
                if source_stat(source)!=stamp or sha(source)!=source_sha or source_stat(source)!=stamp:
                    raise ValueError('Source changed before publication')
                if pre_publish is not None:pre_publish()
        if source_stat(source)!=stamp or sha(source)!=source_sha or source_stat(source)!=stamp:
            raise ValueError('Source changed during FFN expansion')
    return {'method':'zero_channels_all_dense_Qwen2_FFN_v117','source':str(source),'source_sha256':source_sha,
            'sha256':digest,'bytes':size,'layers':layout['layers'],'old_hidden':layout['hidden'],
            'new_hidden':layout['new_hidden'],'added_channels_per_layer':channels,
            'added_parameters':3*layout['layers']*layout['width']*channels,
            'old_logical_coefficients_preserved_bitwise':True,'all_added_coefficients_zero':True,
            'new_model_written':output is not None,'native_equivalence_verified':False,
            'scope':'Neutral architecture control; no fit, compression, speed or capability improvement established.'}
