"""Atomic same-layout multirow F16 readout writer; no intermediate GGUFs."""
import hashlib,math,os,shutil,struct
from pathlib import Path
from .reader import GGUF
from .last_ffn import sha
from .provenance import source_stat
from .f16_readout_row import _digest,_layout
from .mixed_ffn import _HashSink
from .rewrite import _output_model


def _patches(model,rows):
    if not isinstance(rows,list) or not 1<=len(rows)<=64:raise ValueError('Use1..64 explicit F16 row patches')
    seen=set();patches=[];reports=[]
    with model.path.open('rb') as handle:
        for item in rows:
            if not isinstance(item,dict) or set(item)!=set(('row_id','source_row_sha256','values')):raise ValueError('Exact row_id/source_row_sha256/values fields required')
            row=item['row_id'];width,vocab,offset,raw=_layout(model,row,item['values'])
            if row in seen:raise ValueError('Duplicate row patch')
            seen.add(row);digest=_digest(item['source_row_sha256']);handle.seek(offset);old=handle.read(len(raw))
            if len(old)!=len(raw) or hashlib.sha256(old).hexdigest()!=digest:raise ValueError('Source row SHA differs')
            values=struct.unpack('<'+str(width)+'e',old)
            if not all(math.isfinite(v) for v in values):raise ValueError('Finite original row required')
            patches.append((offset,raw));reports.append({'row_id':row,'file_offset':offset,'bytes':len(raw),'source_row_sha256':digest,'new_row_sha256':hashlib.sha256(raw).hexdigest(),
              'changed_bytes':sum(a!=b for a,b in zip(old,raw)),'changed_cells':sum(old[i:i+2]!=raw[i:i+2] for i in range(0,len(raw),2)),
              'stored_delta_l2':math.sqrt(math.fsum((a-b)**2 for a,b in zip(values,item['values'])))})
    return sorted(patches),sorted(reports,key=lambda p:p['row_id'])


def _rows(source,output,source_sha256,rows,expected=None,pre_publish=None):
    source=Path(source).resolve(strict=True);digest=_digest(source_sha256);stamp=source_stat(source)
    if sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source SHA/stat changed')
    with GGUF(source) as model:
        patches,reports=_patches(model,rows)
        def write(out):
            position=0
            for offset,raw in patches:
                model.copy_bytes(out,position,offset-position);out.write(raw);position=offset+len(raw)
            model.copy_bytes(out,position,model.size_bytes-position)
        if output is None:
            sink=_HashSink();write(sink);result=sink.digest.hexdigest()
        else:
            expected=_digest(expected);output=Path(output).absolute()
            if output.resolve()==source:raise ValueError('Source overwrite forbidden')
            if shutil.disk_usage(output.parent).free<model.size_bytes+64*1024**2:raise ValueError('Insufficient space plus reserve')
            with _output_model(output) as out:
                write(out);out.flush()
                with os.fdopen(os.dup(out.fileno()),'rb') as handle:
                    handle.seek(0);h=hashlib.sha256()
                    for chunk in iter(lambda:handle.read(1024**2),b''):h.update(chunk)
                result=h.hexdigest()
                if result!=expected:raise ValueError('Output SHA differs from frozen preview')
                if pre_publish:pre_publish()
                if source_stat(source)!=stamp or sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source changed before publication')
        size=model.size_bytes
    if source_stat(source)!=stamp or sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source changed during write/preview')
    return {'method':'atomic_same_layout_multiple_F16_output_rows_v1','source':str(source),'source_sha256':digest,'sha256':result,'bytes':size,'row_count':len(reports),'rows':reports,
      'changed_bytes':sum(p['changed_bytes'] for p in reports),'changed_cells':sum(p['changed_cells'] for p in reports),'all_other_bytes_unchanged':True,
      'input_embeddings_and_metadata_unchanged':True,'output_dtype':'F16','new_model_written':output is not None,'weight_fit_performed':False,'native_effect_verified':False,'full_answer_correctness_verified':False}


def preview_f16_readout_rows(source,*,source_sha256,rows):return _rows(source,None,source_sha256,rows)


def export_f16_readout_rows(source,output,*,source_sha256,rows,expected_sha256,pre_publish=None):return _rows(source,output,source_sha256,rows,expected_sha256,pre_publish)


def serve(root,work):
    import uuid
    from typing import Any
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    root=Path(root).resolve(strict=True);work=Path(work).resolve()
    if not root.is_dir() or not work.is_relative_to(root):raise ValueError('Work must be inside configured root')
    work.mkdir(parents=True,exist_ok=True)
    def allowed(file):
        path=Path(file).expanduser().resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):raise ValueError('Source outside configured root')
        return path
    server=FastMCP('gguf-debugger-multirow-F16-readout-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False))
    def model_preview_f16_output_rows(file:str,source_sha256:str,rows:list[dict[str,Any]])->dict[str,Any]:
        """Preview whole SHA for1..64 disjoint output.weight F16 row replacements in one unchanged-layout ordinaryGGUF. Exact per-row source SHA and already-F16 values required; no conversion/solver/modelwrite. DenseLlama/Qwen2v3<=4GiB/head512MiB/width4096/vocab262144. Every unselected byte including embedding/header/metadata unchanged. No native/fullreply guarantee."""
        return preview_f16_readout_rows(allowed(file),source_sha256=source_sha256,rows=rows)
    @server.tool(annotations=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_export_f16_output_rows(file:str,source_sha256:str,rows:list[dict[str,Any]],expected_sha256:str)->dict[str,Any]:
        """Atomic ONEnewUUIDordinaryGGUF with1..64 disjointF16outputrows,whole-source/per-row/previewSHAsrequired. No source/destinationoverwrite,intermediateGGUF,dtypechange,fitornativeinference. Stored cells mustalreadybeF16. Everyunselectedbyteunchanged. CPU/Metal/native/complete-replyvalidationstillrequired;repeatedexportsarenotidempotent."""
        output=work/(uuid.uuid4().hex+'-F16-output-rows.gguf')
        return {**export_f16_readout_rows(allowed(file),output,source_sha256=source_sha256,rows=rows,expected_sha256=expected_sha256),'file':str(output)}
    server.run(transport='stdio')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);args=parser.parse_args();serve(args.root,args.work)
