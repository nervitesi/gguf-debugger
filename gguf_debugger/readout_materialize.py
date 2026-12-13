"""Materialize a tied F16/F32 readout without changing any existing payload.

Only tensor-count/header/directory expansion, aligned appended output.weight
and its byte-identical embedding copy. No fitting, quantization or execution.
"""
from pathlib import Path
import hashlib,math,os,struct,shutil
from .reader import GGUF
from .last_ffn import sha
from .mixed_ffn import _HashSink
from .provenance import source_stat
from .rewrite import _align,_write_zeros,_output_model


def _layout(model):
    arch=model._meta_scalar('general.architecture')
    if model.version!=3 or arch not in ('llama','qwen2') or model.size_bytes>4*1024**3 or model.tensor_count>2048 or not model.validate()['complete']:
        raise ValueError('Complete single dense Llama/Qwen2 GGUFv3 <=4GiB required')
    if any(k.startswith('split.') for k in model.metadata_value_ranges()):raise ValueError('Shards unsupported')
    tensors=[t for start in range(0,model.tensor_count,1000) for t in model.tensors(offset=start,limit=1000)['items']];names={t['name'] for t in tensors}
    if 'output.weight' in names or 'output.bias' in names:raise ValueError('Requires tied readout without existing output.weight/bias')
    if any('.ffn_exps.' in name or '.ffn_gate_inp.' in name for name in names):raise ValueError('Dense models only')
    emb=model.tensor('token_embd.weight');dims=emb['dimensions']
    if emb['type'] not in ('F16','F32') or len(dims)!=2 or not 1<=dims[0]<=4096 or not 2<=dims[1]<=262144 or emb['nbytes']>512*1024**2:
        raise ValueError('Bounded F16/F32 tied embedding matrix required')
    width,vocab=dims
    if model._meta_scalar(arch+'.embedding_length')!=width or model._meta_scalar(arch+'.vocab_size') not in (None,vocab):raise ValueError('Embedding/model dimensions disagree')
    original_data=model.size_bytes-model.data_offset;offset=_align(original_data,model.alignment)
    name=b'output.weight';entry=struct.pack('<Q',len(name))+name+struct.pack('<I2QIQ',2,width,vocab,emb['type_id'],offset)
    start=_align(model.tensor_info_end+len(entry),model.alignment);size=start+offset+emb['nbytes'];params=sum(math.prod(t['dimensions']) for t in tensors)
    return emb,entry,{'architecture':arch,'width':width,'vocab_size':vocab,'output_type':emb['type'],'output_bytes':emb['nbytes'],'source_stored_elements':params,
        'output_stored_elements':params+width*vocab,'source_tensor_count':model.tensor_count,'output_tensor_count':model.tensor_count+1,
        'source_data_offset':model.data_offset,'new_data_offset':start,'output_relative_offset':offset,'bytes':size}


def _write(model,emb,entry,info,out):
    out.write(struct.pack('<4sIQQ',b'GGUF',3,model.tensor_count+1,model.metadata_count))
    model.copy_bytes(out,24,model.tensor_info_end-24);out.write(entry)
    _write_zeros(out,info['new_data_offset']-out.tell())
    model.copy_bytes(out,model.data_offset,model.size_bytes-model.data_offset)
    _write_zeros(out,info['new_data_offset']+info['output_relative_offset']-out.tell())
    model.copy_bytes(out,emb['file_offset'],emb['nbytes'])
    if out.tell()!=info['bytes']:raise ValueError('Materialized readout byte count mismatch')


def preview_readout_materialization(source,*,source_sha256):
    return _materialize(source,None,source_sha256)


def export_readout_materialization(source,output,*,source_sha256,expected_sha256,pre_publish=None):
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or any(c not in '0123456789abcdef' for c in expected_sha256):raise ValueError('Exact frozen whole-output SHA256 required')
    return _materialize(source,output,source_sha256,expected_sha256,pre_publish)


def _materialize(source,output,source_sha256,expected=None,pre_publish=None):
    source=Path(source).resolve(strict=True);stamp=source_stat(source)
    if sha(source)!=source_sha256 or source_stat(source)!=stamp:raise ValueError('Source SHA/stat changed')
    with GGUF(source) as model:
        emb,entry,info=_layout(model)
        if output is None:
            out=_HashSink();_write(model,emb,entry,info,out);digest=out.digest.hexdigest()
        else:
            if Path(output).resolve()==source:raise ValueError('Source overwrite forbidden')
            if shutil.disk_usage(Path(output).absolute().parent).free<info['bytes']+64*1024**2:raise ValueError('Insufficient space for complete materialized output and reserve')
            with _output_model(output) as out:
                _write(model,emb,entry,info,out);out.flush()
                with os.fdopen(os.dup(out.fileno()),'rb') as stream:
                    stream.seek(0);hasher=hashlib.sha256()
                    for block in iter(lambda:stream.read(1024**2),b''):hasher.update(block)
                digest=hasher.hexdigest()
                if digest!=expected:raise ValueError('Materialized output differs from frozen preview')
                if pre_publish:pre_publish()
                if source_stat(source)!=stamp or sha(source)!=source_sha256 or source_stat(source)!=stamp:raise ValueError('Source changed before atomic publication')
    if source_stat(source)!=stamp or sha(source)!=source_sha256 or source_stat(source)!=stamp:raise ValueError('Source changed during materialization')
    return {'method':'byte_identical_untied_readout_materialization_v1','source':str(source),'source_sha256':source_sha256,'sha256':digest,**info,
        'metadata_values_unchanged':True,'all_original_directory_entries_unchanged':True,'all_original_data_region_bytes_preserved':True,'new_head_equals_input_embedding_bytes':True,
        'new_model_written':output is not None,'new_weight_fit':False,'native_equivalence_verified':False}


def serve(root,work):
    from typing import Any
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    import uuid
    root=Path(root).resolve(strict=True);work=Path(work).resolve()
    if not root.is_dir() or not work.is_relative_to(root):raise ValueError('Work must be inside configured root')
    work.mkdir(parents=True,exist_ok=True)
    def allowed(file):
        path=Path(file).expanduser().resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):raise ValueError('Model outside configured root')
        return path
    server=FastMCP('gguf-debugger-independent-readout-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False))
    def model_preview_untied_readout(file:str,source_sha256:str)->dict[str,Any]:
        """Hash an ordinary GGUF with appended same-dtype byte-identical output.weight, copying tied token_embd without changing old data/metadata. F16/F32 dense Llama/Qwen2v3 <=4GiB, head<=512MiB,width<=4096,vocab<=262144. No model file, coefficients or inference. Native equivalence not certified. SHA required for immutable source."""
        return preview_readout_materialization(allowed(file),source_sha256=source_sha256)
    @server.tool(annotations=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_export_untied_readout(file:str,source_sha256:str,expected_sha256:str)->dict[str,Any]:
        """Export ONE new ordinary GGUF to a fresh work UUID, requiring source and preview whole-model SHA. Every old payload and metadata value preserved; appended independent head equals embedding bytes. No fitting/training/quantization/source overwrite. Native CPU/Metal and full-answer validation mandatory. Repeated export makes a separate file, not an idempotent retry."""
        output=work/(uuid.uuid4().hex+'-untied-readout.gguf')
        return export_readout_materialization(allowed(file),output,source_sha256=source_sha256,expected_sha256=expected_sha256)|{'file':str(output)}
    server.run(transport='stdio')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);args=parser.parse_args();serve(args.root,args.work)
