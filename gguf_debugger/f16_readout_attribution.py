"""Read-only, source-bound attribution of one separate F16 output-row change.

Matched passive native result_norm snapshots; all bytes outside that row
must be identical. No solve, edit, neuron intervention or semantic diagnosis.
"""
import math,struct
from pathlib import Path
from .reader import GGUF
from .output_inverse import _snapshot,dot
from .ffn_contrast import _bindings,_verify,_publish
from .provenance import source_stat
from .traces import iter_events


def _snapshot_checked(file,allowed,index):
    path=allowed(file)
    if path.stat().st_size>8*1024**2:raise ValueError('Trace exceeds8MiB')
    events=list(iter_events(path,max_scan_bytes=8*1024**2))
    if not events or events[0].get('event')!='run':raise ValueError('Native run required')
    sources=events[0].get('source_files',[])
    if len(sources)!=1:raise ValueError('Single-source native trace required')
    raw=Path(sources[0]['path'])
    if not raw.is_absolute() or raw!=allowed(raw):raise ValueError('Canonical absolute model path required')
    if any(e.get('event','').startswith('debug_') or e.get('event') in ('error','token') for e in events):
        raise ValueError('Passive unedited fixed replay required')
    summary=events[-1]
    if summary.get('event')!='summary' or summary.get('status')!='completed' or summary.get('tensor_omissions') or summary.get('requests_skipped_by_event_cap',0):
        raise ValueError('Completed capture without omissions required')
    return _snapshot(str(path),allowed,frame_index=index)


def _layout(path,width,vocab,row):
    with GGUF(path) as m:
        arch=m._meta_scalar('general.architecture')
        if m.version!=3 or arch not in ('llama','qwen2') or m.size_bytes>4*1024**3 or m.tensor_count>2048 or not m.validate()['complete']:
            raise ValueError('Complete dense Llama/Qwen2v3 <=4GiB required')
        if any(k.startswith('split.') for k in m.metadata_value_ranges()):raise ValueError('Shards unsupported')
        names={t['name'] for start in range(0,m.tensor_count,1000) for t in m.tensors(offset=start,limit=1000)['items']}
        if 'output.bias' in names or any('.ffn_exps.' in n or '.ffn_gate_inp.' in n for n in names):raise ValueError('Bias-free dense readout required')
        head=m.tensor('output.weight')
        if head['type']!='F16' or head['dimensions']!=[width,vocab] or head['nbytes']>512*1024**2:raise ValueError('Separate bounded matching F16 output.weight required')
        if m._meta_scalar(arch+'.embedding_length')!=width:raise ValueError('Model hidden width differs')
        return head['file_offset']+row*width*2,m.size_bytes


def _equal_region(a,b,start,count):
    a.seek(start);b.seek(start)
    while count:
        n=min(count,1024**2);x=a.read(n);y=b.read(n)
        if len(x)!=n or len(y)!=n or x!=y:raise ValueError('Every file byte outside selected F16 output row must match')
        count-=n


def explain_f16_output_row_change(before_trace_file,after_trace_file,frame_index,row_id,contrast_token_id,allowed,top_k=24,output=None,pre_publish=None):
    if type(frame_index) is not int or not 0<=frame_index<16 or type(top_k) is not int or not 1<=top_k<=64:
        raise ValueError('Use frame0..15 and top_k1..64')
    if any(type(t) is not int or not 0<=t<262144 for t in (row_id,contrast_token_id)) or row_id==contrast_token_id:
        raise ValueError('Two distinct bounded integer output IDs required')
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):raise FileExistsError('Use fresh attribution report path')
    pre=[_snapshot_checked(f,allowed,frame_index) for f in (before_trace_file,after_trace_file)]
    bindings=_bindings([p for r in pre for p in [r['model'],*r['files']]])
    recs=[_snapshot_checked(f,allowed,frame_index) for f in (before_trace_file,after_trace_file)]
    for a,b in zip(pre,recs):
        if a['model']!=b['model'] or a['files']!=b['files'] or any(source_stat(p)!=bindings[str(p)]['stat'] for p in [b['model'],*b['files']]):raise ValueError('Inputs changed during readout binding')
    before,after=recs;width=len(before['activation']);vocab=len(before['logits'])
    if not 1<=width<=4096 or len(after['activation'])!=width or len(after['logits'])!=vocab or max(row_id,contrast_token_id)>=vocab:
        raise ValueError('Snapshot/readout geometry differs')
    for key in ('prompt_token_ids','replay_token_ids','ctx_size','threads','gpu_layers_requested','sampling','llama_commit','architecture','tensor_data_byte_order'):
        if before['run'].get(key)!=after['run'].get(key):raise ValueError('Require matched native runtime and fixed prefix')
    if before['tokenizer']!=after['tokenizer'] or before['run']['tensor_data_byte_order']!='little':raise ValueError('Same little-endian native tokenizer required')
    if any(before['frame'][k]!=after['frame'][k] for k in ('phase','input_position','input_token_id')):raise ValueError('Prediction histories differ')
    h=before['activation']
    if struct.pack('<'+str(width)+'f',*h)!=struct.pack('<'+str(width)+'f',*after['activation']):raise ValueError('Final native activations must be BYTE identical')
    raw_logits=[struct.pack('<'+str(vocab)+'f',*r['logits']) for r in recs];cut=row_id*4
    if raw_logits[0][:cut]!=raw_logits[1][:cut] or raw_logits[0][cut+4:]!=raw_logits[1][cut+4:]:raise ValueError('Nonselected native logits must be BYTE identical')
    layouts=[_layout(r['model'],width,vocab,row_id) for r in recs]
    if layouts[0]!=layouts[1]:raise ValueError('Require identical GGUF layout and size')
    offset,size=layouts[0]
    with before['model'].open('rb') as a,after['model'].open('rb') as b:
        _equal_region(a,b,0,offset);_equal_region(a,b,offset+width*2,size-offset-width*2)
        a.seek(offset);b.seek(offset);old_raw=a.read(width*2);new_raw=b.read(width*2)
    old=struct.unpack('<'+str(width)+'e',old_raw);new=struct.unpack('<'+str(width)+'e',new_raw)
    if not all(math.isfinite(v) for v in [*old,*new]):raise ValueError('Finite stored row required')
    terms=[(y-x)*v for x,y,v in zip(old,new,h)];total=math.fsum(terms)
    reconstructed=[dot(w,h) for w in (old,new)];observed=[r['logits'][row_id] for r in recs]
    errors=[abs(x-y) for x,y in zip(reconstructed,observed)]
    if max(errors)>.001 or abs(total-(observed[1]-observed[0]))>.002:raise ValueError('Stored F16 rows do not reconstruct native row within .001')
    selected=sorted((i for i,t in enumerate(terms) if t!=0),key=lambda i:(-abs(terms[i]),i))[:top_k];chosen=set(selected)
    cells=[{'cell':i,'before_weight':old[i],'after_weight':new[i],'weight_change':new[i]-old[i],'native_activation':h[i],'signed_logit_contribution':terms[i],'before_file_offset':offset+i*2,'after_file_offset':offset+i*2} for i in selected]
    result={'method':'native_same_state_single_F16_output_row_attribution_v1','before_model':str(before['model']),'after_model':str(after['model']),'row_id':row_id,'contrast_token_id':contrast_token_id,'frame_index':frame_index,
        'width':width,'vocab_size':vocab,'selected_row_file_offset':offset,'selected_row_bytes':width*2,
        'every_other_file_byte_identical':True,'actual_final_norm_BYTE_identical':True,'all_nonselected_native_logit_BYTES_identical':True,'native_fixed_prefix_execution_verified':True,
        'native_before_logit':observed[0],'native_after_logit':observed[1],'native_row_logit_change':observed[1]-observed[0],
        'native_before_gap':before['logits'][row_id]-before['logits'][contrast_token_id],'native_after_gap':after['logits'][row_id]-after['logits'][contrast_token_id],
        'stored_before_logit':reconstructed[0],'stored_after_logit':reconstructed[1],'stored_row_reconstruction_errors':errors,
        'all_cells_signed_sum':total,'all_positive_sum':math.fsum(t for t in terms if t>0),'all_negative_sum':math.fsum(t for t in terms if t<0),
        'top_signed_sum':math.fsum(terms[i] for i in selected),'unlisted_signed_sum':math.fsum(t for i,t in enumerate(terms) if i not in chosen),'top_cells':cells,
        'changed_cells':sum(old_raw[i:i+2]!=new_raw[i:i+2] for i in range(0,width*2,2)),'changed_bytes':sum(a!=b for a,b in zip(old_raw,new_raw)),
        'new_fit':False,'new_model':False,'safe_individual_cell_edit_proven':False,'full_answer_correctness_verified':False,
        'scope':'Arithmetic attribution at one matched recorded state, not semantic neuron labeling, intervention, safe independent cell repair or response improvement. Positive/negative cells may cancel. Fresh21 diagnostic states must remain NEVERFIT.',
        'input_bindings':bindings}
    def final_verify():
        if pre_publish:pre_publish()
        _verify(bindings,allowed)
    if output is not None:_publish(output,result,final_verify);result={**result,'report_file':str(Path(output).absolute())}
    else:final_verify()
    return result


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
        if not path.is_file() or not path.is_relative_to(root):raise ValueError('File outside configured root')
        return path
    server=FastMCP('gguf-debugger-F16-readout-attribution-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_explain_f16_output_row_change(before_trace_file:str,after_trace_file:str,frame_index:int,row_id:int,contrast_token_id:int,top_k:int=24)->dict[str,Any]:
        """Explain a single F16 output.weight row change from TWO matched passive fixed-prefix native result_norm recordings. Require every other file byte, tokenizer, runtime, final norm and nonselected logits identical; reconstruct native row within .001. Return signed cell contributions, actual stored values/offsets and conserved top/unlisted/positive/negative sums. <=16frames,data<=1MiB,logits<=16MiB,models<=4GiB. No fitting/model edits/inference/safe-cell intervention claim. Fresh report UUID per request; inputs freshly SHA/stat bound, no cache."""
        return explain_f16_output_row_change(before_trace_file,after_trace_file,frame_index,row_id,contrast_token_id,allowed,top_k=top_k,output=work/(uuid.uuid4().hex+'-F16-row-attribution.json'))
    server.run(transport='stdio')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);args=parser.parse_args();serve(args.root,args.work)
