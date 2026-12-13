"""Read-only signed gap attribution for 1..64 stored F16 output-row edits."""
import math,struct
from pathlib import Path
from .editing import _hidden_states
from .logits import _read_index,_read_row,MATCHED_CONFIG,_config_value
from .traces import iter_events
from .provenance import source_stat
from .f16_readout_attribution import _layout,_equal_region
from .f16_readout_attribution_prefill import _allow_prefill_states
from .ffn_contrast import _bindings,_verify,_publish


def _snapshot(file,allowed,index):
    path=allowed(file)
    if path.stat().st_size>8*1024**2:raise ValueError('Trace exceeds8MiB')
    events=list(iter_events(path,max_scan_bytes=8*1024**2))
    if not events or events[0].get('event')!='run':raise ValueError('Native run required')
    run=events[0];summary=events[-1];sources=run.get('source_files',[])
    if len(sources)!=1 or run.get('n_predict')!=0 or run.get('adapter_files') or run.get('interactive') or run.get('gate_key_execution') or run.get('compact_path_execution'):
        raise ValueError('Passive unadapted fixed-replay single-source native capture required')
    if any(e.get('event','').startswith('debug_') or e.get('event') in ('error','token') for e in events):
        raise ValueError('Unedited fixed replay without generation required')
    if summary.get('event')!='summary' or summary.get('status')!='completed' or summary.get('tensor_omissions') or summary.get('requests_skipped_by_event_cap',0):
        raise ValueError('Completed capture without omissions required')
    raw=Path(sources[0]['path']);model=allowed(raw)
    if not raw.is_absolute() or raw!=model or sources[0].get('stat')!=source_stat(model):raise ValueError('Canonical stat-bound model required')
    lp=allowed(str(path)+'.logits.bin');dp=allowed(str(path)+'.data.bin')
    if lp.stat().st_size>64*1024**2 or dp.stat().st_size>2*1024**2:raise ValueError('Bounded64MiB logits/2MiB states required')
    _,run,frames,sidecar,tokenizer=_read_index(path)
    if not 1<=len(frames)<=64 or index>=len(frames):raise ValueError('Require1..64 frames and existing selected frame')
    states=_hidden_states(path,run);_allow_prefill_states(states,frames,run);f=frames[index]
    h=states.get((f['phase'],f['input_position']))
    if h is None or not 1<=len(h)<=4096:raise ValueError('Complete bounded final norm required')
    with sidecar.open('rb') as stream:
        stream.seek(f['offset_bytes']);z=list(_read_row(stream,f['vocab_size'],run['tensor_data_byte_order']))
    if not all(math.isfinite(v) for v in [*h,*z]) or not 2<=len(z)<=262144 or run['tensor_data_byte_order']!='little':raise ValueError('Finite little-endian native vectors required')
    return {'path':path,'model':model,'run':run,'frame':f,'activation':h,'logits':z,'tokenizer':tokenizer,'files':[path,lp,dp]}


def explain_f16_output_gap_change(before_trace_file,after_trace_file,frame_index,edited_row_ids,token_a,token_b,allowed,top_k=24,output=None,pre_publish=None):
    if type(frame_index) is not int or not 0<=frame_index<64 or type(top_k) is not int or not 1<=top_k<=64:raise ValueError('Frame0..63 and top_k1..64 required')
    if not isinstance(edited_row_ids,list) or not 1<=len(edited_row_ids)<=64 or any(type(t) is not int or not 0<=t<262144 for t in edited_row_ids) or len(set(edited_row_ids))!=len(edited_row_ids):
        raise ValueError('Require1..64 unique bounded edited integer row IDs')
    if any(type(t) is not int or not 0<=t<262144 for t in (token_a,token_b)) or token_a==token_b:raise ValueError('Distinct bounded contrast IDs required')
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):raise FileExistsError('Fresh report path required')
    pre=[_snapshot(f,allowed,frame_index) for f in (before_trace_file,after_trace_file)]
    bindings=_bindings([p for rec in pre for p in [rec['model'],*rec['files']]])
    before,after=[_snapshot(f,allowed,frame_index) for f in (before_trace_file,after_trace_file)]
    _verify(bindings,allowed)
    h=before['activation'];width=len(h);vocab=len(before['logits'])
    if len(after['activation'])!=width or len(after['logits'])!=vocab or max(*edited_row_ids,token_a,token_b)>=vocab:raise ValueError('Matching model geometry and valid IDs required')
    if before['tokenizer']!=after['tokenizer'] or any(_config_value(before['run'],k)!=_config_value(after['run'],k) for k in MATCHED_CONFIG):raise ValueError('Matched tokenizer/runtime configuration required')
    if any(before['run'].get(k)!=after['run'].get(k) for k in ('prompt_token_ids','replay_token_ids')) or any(before['frame'][k]!=after['frame'][k] for k in ('phase','input_position','input_token_id')):
        raise ValueError('Identical fixed input histories required')
    pack=lambda values:struct.pack('<'+str(len(values))+'f',*values)
    if pack(h)!=pack(after['activation']):raise ValueError('Final norm must be BYTE identical; weight-only attribution invalid after state divergence')
    aa=bytearray(pack(before['logits']));bb=bytearray(pack(after['logits']))
    for row in edited_row_ids:aa[row*4:row*4+4]=bb[row*4:row*4+4]=bytes(4)
    if aa!=bb:raise ValueError('Unselected native logits must be BYTE identical')
    rows=sorted(edited_row_ids);layout=[_layout(r['model'],width,vocab,0) for r in (before,after)]
    if layout[0]!=layout[1]:raise ValueError('Identical GGUF layout and file size required')
    head,size=layout[0];stored={};reports=[]
    with before['model'].open('rb') as f,after['model'].open('rb') as g:
        cursor=0
        for row in rows:
            offset=head+row*width*2;_equal_region(f,g,cursor,offset-cursor);cursor=offset+width*2
        _equal_region(f,g,cursor,size-cursor)
        for row in sorted(set(rows+[token_a,token_b])):
            offset=head+row*width*2;f.seek(offset);g.seek(offset);raws=[f.read(width*2),g.read(width*2)]
            values=[struct.unpack('<'+str(width)+'e',v) for v in raws]
            if not all(math.isfinite(v) for vector in values for v in vector):raise ValueError('Finite stored F16 rows required')
            dots=[math.fsum(w*x for w,x in zip(vector,h)) for vector in values];observed=[r['logits'][row] for r in (before,after)]
            errors=[abs(a-b) for a,b in zip(dots,observed)]
            if max(errors)>.001:raise ValueError('Stored F16 rows fail native reconstruction cap.001')
            terms=[(b-a)*x for a,b,x in zip(*values,h)]
            stored[row]=(values,terms)
            reports.append({'row_id':row,'listed_as_edited':row in rows,'file_offset':offset,'changed_cells':sum(raws[0][i:i+2]!=raws[1][i:i+2] for i in range(0,width*2,2)),
              'native_before':observed[0],'native_after':observed[1],'native_change':observed[1]-observed[0],'stored_change':math.fsum(terms),'positive_sum':math.fsum(v for v in terms if v>0),'negative_sum':math.fsum(v for v in terms if v<0),'reconstruction_errors':errors})
    va,ta=stored[token_a];vb,tb=stored[token_b];terms=[a-b for a,b in zip(ta,tb)]
    selected=sorted((i for i,v in enumerate(terms) if v!=0),key=lambda i:(-abs(terms[i]),i))[:top_k];chosen=set(selected)
    native=[r['logits'][token_a]-r['logits'][token_b] for r in (before,after)]
    result={'method':'native_same_state_multirow_F16_gap_attribution_v1','frame_index':frame_index,'token_a':token_a,'token_b':token_b,'gap_orientation':'token_a minus token_b','edited_row_ids':rows,'width':width,'vocab_size':vocab,
      'native_gap_before':native[0],'native_gap_after':native[1],'native_gap_change':native[1]-native[0],'stored_gap_change':math.fsum(terms),'native_minus_stored_change':native[1]-native[0]-math.fsum(terms),
      'positive_sum':math.fsum(v for v in terms if v>0),'negative_sum':math.fsum(v for v in terms if v<0),'top_signed_sum':math.fsum(terms[i] for i in selected),'unlisted_signed_sum':math.fsum(v for i,v in enumerate(terms) if i not in chosen),
      'top_cells':[{'cell':i,'native_activation':h[i],'a_before_weight':va[0][i],'a_after_weight':va[1][i],'b_before_weight':vb[0][i],'b_after_weight':vb[1][i],'signed_gap_contribution':terms[i],'a_file_offset':head+token_a*width*2+i*2,'b_file_offset':head+token_b*width*2+i*2} for i in selected],
      'rows':reports,'native_argmax_before':max(range(vocab),key=before['logits'].__getitem__),'native_argmax_after':max(range(vocab),key=after['logits'].__getitem__),
      'all_unselected_file_bytes_identical':True,'all_unselected_logit_bytes_identical':True,'final_norm_byte_identical':True,'input_bindings':bindings,
      'new_fit':False,'new_model':False,'safe_individual_cell_edit_proven':False,'full_answer_correctness_verified':False,
      'scope':'Signed arithmetic attribution at ONE matched fixed-prefix state; not neuron semantics, causal intervention, generalization or safe independent cell removal. Does not authorize fitting diagnostic/evaluation activations.'}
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
        if not path.is_file() or not path.is_relative_to(root):raise ValueError('Input outside configured root')
        return path
    server=FastMCP('gguf-debugger-multirow-gap-attribution-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False))
    def model_explain_f16_output_gap_change(before_trace_file:str,after_trace_file:str,frame_index:int,edited_row_ids:list[int],token_a:int,token_b:int,top_k:int=24)->dict[str,Any]:
        """Signed F16 weight-cell attribution of token_a-minus-token_b gap at one matched native fixed replay state. 1..64 edited rows, frames0..63; every other GGUF byte/logit and final norm must match. Root/stat/SHA bound, no modelwrite/fit/inference. Reports cancellation, native residual, other edited rows and argmax. NOT safe repair or answer correctness proof."""
        return explain_f16_output_gap_change(before_trace_file,after_trace_file,frame_index,edited_row_ids,token_a,token_b,allowed,top_k,work/(uuid.uuid4().hex+'-gap-attribution.json'))
    server.run(transport='stdio')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);a=parser.parse_args();serve(a.root,a.work)
