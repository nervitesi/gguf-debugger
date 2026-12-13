"""Bounded, same-layout single F16 output-row preview and atomic export.

Input cells must already be exactly representable as F16. No solver, dtype
conversion, tied-embedding edit or semantic guarantee is implicit in a write.
"""
import hashlib,math,os,shutil,struct
from pathlib import Path
from .reader import GGUF
from .last_ffn import sha
from .provenance import source_stat
from .mixed_ffn import _HashSink
from .rewrite import _output_model


def _digest(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Exact lower-case SHA256 required')
    return value


def _layout(model,row_id,values):
    arch=model._meta_scalar('general.architecture')
    if model.version!=3 or arch not in ('llama','qwen2') or model.size_bytes>4*1024**3 or model.tensor_count>2048 or not model.validate()['complete']:
        raise ValueError('Complete dense single Llama/Qwen2 GGUFv3 <=4GiB required')
    if any(k.startswith('split.') for k in model.metadata_value_ranges()):raise ValueError('Shards unsupported')
    names={t['name'] for start in range(0,model.tensor_count,1000) for t in model.tensors(offset=start,limit=1000)['items']}
    if 'output.bias' in names or any('.ffn_exps.' in n or '.ffn_gate_inp.' in n for n in names):raise ValueError('Bias-free dense readout required')
    head=model.tensor('output.weight');dims=head['dimensions']
    if head['type']!='F16' or len(dims)!=2 or not 1<=dims[0]<=4096 or not 2<=dims[1]<=262144 or head['nbytes']>512*1024**2:
        raise ValueError('Separate bounded F16 output.weight required; no implicit conversion')
    width,vocab=dims
    if type(row_id) is not int or not 0<=row_id<vocab:raise ValueError('Valid integer output row required')
    if model._meta_scalar(arch+'.embedding_length')!=width:raise ValueError('Hidden width differs')
    if not isinstance(values,list) or len(values)!=width or any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
        raise ValueError('One finite coefficient per output-row cell required')
    try:raw=struct.pack('<'+str(width)+'e',*values);stored=struct.unpack('<'+str(width)+'e',raw)
    except (OverflowError,struct.error) as exc:raise ValueError('F16 coefficient overflow') from exc
    if any(a!=b for a,b in zip(values,stored)):raise ValueError('Cells must already be F16; explicit rounding required')
    return width,vocab,head['file_offset']+row_id*width*2,raw


def preview_f16_readout_row(source,*,source_sha256,row_id,source_row_sha256,values):
    return _row(source,None,source_sha256,row_id,source_row_sha256,values)


def export_f16_readout_row(source,output,*,source_sha256,row_id,source_row_sha256,values,expected_sha256,pre_publish=None):
    return _row(source,output,source_sha256,row_id,source_row_sha256,values,_digest(expected_sha256),pre_publish)


def _row(source,output,digest,row_id,old_digest,values,expected=None,pre_publish=None):
    digest=_digest(digest);old_digest=_digest(old_digest);source=Path(source).resolve(strict=True);stamp=source_stat(source)
    if sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source SHA/stat changed')
    with GGUF(source) as model:
        width,vocab,offset,raw=_layout(model,row_id,values)
        with source.open('rb') as f:f.seek(offset);old=f.read(width*2)
        if hashlib.sha256(old).hexdigest()!=old_digest:raise ValueError('Source row SHA differs')
        old_values=struct.unpack('<'+str(width)+'e',old)
        if not all(math.isfinite(v) for v in old_values):raise ValueError('Nonfinite source row')
        def write(out):
            model.copy_bytes(out,0,offset);out.write(raw);model.copy_bytes(out,offset+len(raw),model.size_bytes-offset-len(raw))
        if output is None:
            out=_HashSink();write(out);result=out.digest.hexdigest()
        else:
            output=Path(output).absolute()
            if output.resolve()==source:raise ValueError('Source overwrite forbidden')
            if shutil.disk_usage(output.parent).free<model.size_bytes+64*1024**2:raise ValueError('Insufficient space for output plus reserve')
            with _output_model(output) as out:
                write(out);out.flush()
                with os.fdopen(os.dup(out.fileno()),'rb') as check:
                    check.seek(0);hasher=hashlib.sha256()
                    for chunk in iter(lambda:check.read(1024**2),b''):hasher.update(chunk)
                result=hasher.hexdigest()
                if result!=expected:raise ValueError('Output SHA differs from frozen preview')
                if pre_publish:pre_publish()
                if source_stat(source)!=stamp or sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source changed before publication')
    if source_stat(source)!=stamp or sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source changed during row operation')
    return {'method':'same_layout_single_F16_output_row_v1','source':str(source),'source_sha256':digest,'sha256':result,'row_id':row_id,
        'width':width,'vocab_size':vocab,'row_file_offset':offset,'selected_bytes':len(raw),'source_row_sha256':old_digest,'new_row_sha256':hashlib.sha256(raw).hexdigest(),
        'changed_bytes':sum(a!=b for a,b in zip(old,raw)),'changed_cells':sum(a!=b for a,b in zip(old_values,values)),
        'stored_delta_l2':math.sqrt(math.fsum((a-b)**2 for a,b in zip(old_values,values))),'bytes':source.stat().st_size,
        'output_dtype':'F16','header_and_all_other_bytes_unchanged':True,'input_embeddings_unchanged':True,'new_model_written':output is not None,
        'weight_fit_performed':False,'native_effect_verified':False,'full_answer_correctness_verified':False}


def serve(root,work):
    from typing import Any
    import uuid
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    root=Path(root).resolve(strict=True);work=Path(work).resolve()
    if not root.is_dir() or not work.is_relative_to(root):raise ValueError('Work must be inside configured root')
    work.mkdir(parents=True,exist_ok=True)
    def allowed(file):
        path=Path(file).expanduser().resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):raise ValueError('File outside configured root')
        return path
    server=FastMCP('gguf-debugger-f16-output-row-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False))
    def model_preview_f16_output_row(file:str,source_sha256:str,row_id:int,source_row_sha256:str,values:list[float])->dict[str,Any]:
        """Hash a single separate F16 output.weight row replacement; cells must already be exactly F16. Source whole SHA and old row SHA required. Keeps every other file byte including embeddings, header and dtype. No solve, inference or semantic guarantee. Dense single Llama/Qwen2v3 <=4GiB."""
        return preview_f16_readout_row(allowed(file),source_sha256=source_sha256,row_id=row_id,source_row_sha256=source_row_sha256,values=values)
    @server.tool(annotations=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_export_f16_output_row(file:str,source_sha256:str,row_id:int,source_row_sha256:str,values:list[float],expected_sha256:str)->dict[str,Any]:
        """Write a fresh UUID GGUF with one explicitly rounded F16 row; require source/old-row/preview hashes. Atomic no-overwrite, no dtype conversion or embedding edit. Does not validate activation constraints or full answers; native checks required separately. Repeated exports create separate files."""
        output=work/(uuid.uuid4().hex+'-f16-output-row.gguf')
        return export_f16_readout_row(allowed(file),output,source_sha256=source_sha256,row_id=row_id,source_row_sha256=source_row_sha256,values=values,expected_sha256=expected_sha256)|{'file':str(output)}
    server.run(transport='stdio')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);args=parser.parse_args();serve(args.root,args.work)
