"""Atomic single last-FFN F16/F32-to-F32 writing with sparse direct factors.

Only one tensor is rewritten. Every other tensor's raw payload and all
metadata bytes remain identical, though GGUF directory offsets/data move.
No native execution or semantic/numerical preservation is certified here.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import struct

from .last_ffn import sha
from .provenance import source_stat
from .reader import GGUF
from .rewrite import _align,_output_model,_write_zeros


class _HashSink:
    def __init__(self):self.digest=hashlib.sha256();self.position=0
    def write(self,value):self.digest.update(value);self.position+=len(value);return len(value)
    def tell(self):return self.position


def _write_content(model,tensor,replacement,directory,out):
    model.copy_bytes(out,0,model.metadata_end)
    for entry,offset in directory:
        encoded=entry['name'].encode('utf-8');dims=entry['dimensions'];kind=0 if entry['name']==tensor['name'] else entry['type_id']
        out.write(struct.pack('<Q',len(encoded)));out.write(encoded);out.write(struct.pack('<I'+str(len(dims))+'QIQ',len(dims),*dims,kind,offset))
    start=_align(out.tell(),model.alignment);_write_zeros(out,start-out.tell())
    for entry,offset in directory:
        _write_zeros(out,start+offset-out.tell())
        if entry['name']==tensor['name']:out.write(replacement)
        else:model.copy_bytes(out,entry['file_offset'],entry['nbytes'])
    return start


def export_mixed_ffn(source,patch_file,output,*,conversion_only=False):
    patch_file=Path(patch_file).resolve(strict=True)
    if patch_file.stat().st_size>1024**2:raise ValueError('Mixed patch exceeds1MiB')
    return _mixed(source,json.loads(patch_file.read_text()),output,conversion_only=conversion_only)


def preview_mixed_ffn(source,patch):
    """Hash the actual serialized stream without creating a model file."""
    return _mixed(source,patch,None,preview=True)


def export_mixed_ffn_values(source,patch,output,*,expected_sha256,pre_publish=None):
    """Internal receipt export with mandatory whole-file SHA and final binding check."""
    return _mixed(source,patch,output,expected_sha256=expected_sha256,pre_publish=pre_publish)


def _mixed(source,patch,output,*,conversion_only=False,preview=False,expected_sha256=None,pre_publish=None):
    source=Path(source).resolve(strict=True);output=Path(output).absolute() if output is not None else None
    if type(conversion_only) is not bool or (output is not None and source==output.resolve()):raise ValueError('Refuse source overwrite/invalid conversion flag')
    if not preview and output is None:raise ValueError('Output required')
    if expected_sha256 is not None and (not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or any(c not in '0123456789abcdef' for c in expected_sha256)):
        raise ValueError('Use exact lower-case candidate SHA256')
    if not isinstance(patch,dict) or source.stat().st_size>4*1024**3:raise ValueError('Mixed source/patch exceeds bounds')
    stamp=source_stat(source)
    if patch.get('method') not in ('mixed_last_ffn_f32_v70','dense_last_ffn_f32_v1') or patch.get('schema')!=1 or sha(source)!=patch.get('source_sha256'):
        raise ValueError('Mixed export requires exact original source SHA/schema')
    with GGUF(source) as model:
        arch=model._meta_scalar('general.architecture');layers=model._meta_scalar(str(arch)+'.block_count')
        if arch not in ('llama','qwen2') or type(layers) is not int or not 1<=layers<=128 or model.tensor_count>4096 or not model.validate()['complete']:
            raise ValueError('Use complete dense Llama/Qwen2')
        tensor=model.tensor(f'blk.{layers-1}.ffn_down.weight');hidden,width=tensor['dimensions']
        size=2 if tensor['type']=='F16' else 4;fmt='e' if size==2 else 'f'
        if (tensor!=patch.get('tensor') or tensor['type'] not in ('F16','F32') or not 1<=width<=4096 or not 1<=hidden<=8192 or tensor['nbytes']>size*8*1024**2 or
            (patch['method']=='mixed_last_ffn_f32_v70' and tensor['type']!='F16')):
            raise ValueError('Use bounded exact original last F16/F32 down tensor')
        max_columns=patch.get('max_columns',128)
        if (type(max_columns) is not int or max_columns not in (128,512) or
            (max_columns!=128 and patch['method']!='dense_last_ffn_f32_v1')):raise ValueError('Dense F32 max_columns must be128(default) or explicit512')
        columns=patch.get('columns');factors=patch.get('factors')
        if (not isinstance(columns,list) or not 1<=len(columns)<=max_columns or columns!=sorted(set(columns)) or any(type(c) is not int or not 0<=c<hidden for c in columns) or
            not isinstance(factors,list) or not 1<=len(factors)<=16):raise ValueError('Invalid sparse factors')
        for factor in factors:
            if (not isinstance(factor,dict) or not isinstance(factor.get('direction'),list) or len(factor['direction'])!=width or
                not isinstance(factor.get('solution'),list) or len(factor['solution'])!=len(columns) or
                any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1e6 for v in factor['direction']+factor['solution'])):
                raise ValueError('Invalid finite factor geometry')
        replacement=bytearray();delta_squared=[];changed=0
        with source.open('rb') as f:
            f.seek(tensor['file_offset'])
            for row in range(width):
                original=struct.unpack('<'+str(hidden)+fmt,f.read(size*hidden))
                if not all(math.isfinite(v) for v in original):raise ValueError('Nonfinite source coefficients')
                values=list(original)
                if not conversion_only:
                    for i,col in enumerate(columns):
                        value=original[col]+math.fsum(factor['direction'][row]*factor['solution'][i] for factor in factors)
                        try:stored=struct.unpack('<f',struct.pack('<f',value))[0]
                        except (OverflowError,struct.error) as exc:raise ValueError('F32 coefficient overflow') from exc
                        if not math.isfinite(stored):raise ValueError('Nonfinite stored coefficient')
                        values[col]=stored;delta_squared.append((stored-original[col])**2);changed+=stored!=original[col]
                replacement.extend(struct.pack('<'+str(hidden)+'f',*values))
        norm=math.sqrt(math.fsum(delta_squared))
        if norm>100:raise ValueError('Stored F32 delta exceeds L2=100')
        tensors=[]
        for offset in range(0,model.tensor_count,200):tensors+=model.tensors(offset=offset,limit=200)['items']
        position=0;directory=[]
        for entry in tensors:
            offset=_align(position,model.alignment);size=len(replacement) if entry['name']==tensor['name'] else entry['nbytes']
            directory.append((entry,offset));position=offset+size
        if preview:
            sink=_HashSink();_write_content(model,tensor,replacement,directory,sink)
            if source_stat(source)!=stamp:raise ValueError('Source changed during mixed preview')
            return {'sha256':sink.digest.hexdigest(),'bytes':sink.tell(),'stored_delta_l2':norm,'changed_numeric_coefficients':changed,'new_model_file_written':False}
        with _output_model(output) as out:
            start=_write_content(model,tensor,replacement,directory,out)
            out.flush();h=hashlib.sha256()
            with os.fdopen(os.dup(out.fileno()),'rb') as check,source.open('rb') as original:
                check.seek(0)
                for block in iter(lambda:check.read(1048576),b''):h.update(block)
                # Header/metadata copied literally; only tensor directory changes.
                original.seek(0);check.seek(0);assert check.read(model.metadata_end)==original.read(model.metadata_end)
                for entry,offset in directory:
                    if entry['name']==tensor['name']:
                        check.seek(start+offset);assert check.read(len(replacement))==replacement
                        continue
                    original.seek(entry['file_offset']);check.seek(start+offset);remaining=entry['nbytes']
                    while remaining:
                        count=min(1048576,remaining)
                        if original.read(count)!=check.read(count):raise ValueError('Unchanged tensor payload differs')
                        remaining-=count
            if source_stat(source)!=stamp:raise ValueError('Source changed during mixed export')
            if expected_sha256 is not None and h.hexdigest()!=expected_sha256:raise ValueError('Mixed candidate SHA differs before publication')
            if pre_publish is not None:pre_publish()
        return {'file':str(output.resolve()),'sha256':h.hexdigest(),'source_sha256':patch['source_sha256'],'tensor':tensor['name'],'conversion_only':conversion_only,
            'storage_type':'F32','bytes':output.stat().st_size,'source_bytes':source.stat().st_size,'changed_numeric_coefficients':changed,'stored_delta_l2':norm,
            'unchanged_tensor_payloads_verified':model.tensor_count-1,'metadata_bytes_identical':True,'unselected_coefficients_numerically_unchanged':True,
            'whole_file_bytes_identical_outside_tensor':False,'scope':'Directory offsets/storage change; all other tensor payloads identical. No native/quality/efficiency claim.','training_applied':False}
