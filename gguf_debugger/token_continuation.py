"""Exact token-prefix then greedy suffix in one existing interactive context.

The controller uses consumed-pause receipts, never appended prompt text. No
native rebuild, weights/activation edits, adapters, training or retokenization.
"""
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

from .last_ffn import sha
from .logits import _read_index,_read_row
from .provenance import source_stat
from .reader import GGUF
from .traces import iter_events


def verify_recording(trace,request,identity):
    """Check actual inputs, forced prefix, greedy suffix and unused final row."""
    path=Path(trace);stamp=source_stat(path)
    if path.stat().st_size>32*1024**2:raise ValueError('Continuation trace exceeds32MiB')
    bound_files=[path,Path(str(path)+'.logits.bin')]+([Path(str(path)+'.data.bin')] if request['tracing'] else [])
    bindings={}
    for file in bound_files:
        file_stamp=source_stat(file);digest=sha(file)
        if source_stat(file)!=file_stamp:raise ValueError('Continuation snapshot changed while binding')
        bindings[str(file)]={'stat':file_stamp,'sha256':digest}
    events=list(iter_events(path,max_scan_bytes=32*1024**2));run=events[0]
    if (not run.get('interactive') or not run.get('stop_at_eog') or run.get('breakpoints') or run.get('adapter_files') or run.get('gate_key_execution') or
        run.get('replay_token_ids') or any(e.get('event') in ('debug_edit','debug_modify') for e in events)):
        raise ValueError('Continuation requires unedited interactive token control only')
    if len(run.get('source_files',[]))!=1 or run['source_files'][0]['path']!=identity['file'] or run['source_files'][0]['stat']!=identity['stat']:
        raise ValueError('Continuation source differs from requested identity')
    prefix=request['token_prefix'];budget=request['max_suffix_tokens'];tokens=[e for e in events if e.get('event')=='token'];summary=events[-1]
    if (run.get('n_predict')!=len(prefix)+budget or run['tokenizer']['vocab_size']!=identity['vocab'] or run.get('tracing_enabled')!=request['tracing'] or
        summary.get('event')!='summary' or summary.get('status')!='completed' or summary.get('stop_reason') not in ('eog','step_limit')):
        raise ValueError('Continuation runtime limits or termination differ')
    if not len(prefix)<len(tokens)<=len(prefix)+budget:raise ValueError('Continuation did not complete prefix and a suffix')
    if [t.get('token_id') for t in tokens[:len(prefix)]]!=prefix or any(t.get('selection')!='forced' or t.get('is_eog') for t in tokens[:len(prefix)]):
        raise ValueError('Continuation forced prefix differs or contains EOG')
    suffix=tokens[len(prefix):]
    if any(t.get('selection')!='greedy' for t in suffix):raise ValueError('Continuation suffix contains a forced selection')
    _,indexed,frames,logits,tokenizer=_read_index(path)
    if tokenizer!=identity['tokenizer_sha256']:raise ValueError('Continuation tokenizer changed')
    evidence=[]
    with logits.open('rb') as f:
        for i,frame in enumerate(frames):
            row=_read_row(f,identity['vocab'],indexed['tensor_data_byte_order'])
            if not all(math.isfinite(v) for v in row):raise ValueError('Continuation contains nonfinite logits')
            if i>=len(tokens):continue  # interactive step limit saves one unused final row
            token=tokens[i];chosen=token['token_id'];argmax=max(range(len(row)),key=row.__getitem__)
            if i>=len(prefix) and chosen!=argmax:raise ValueError('Continuation suffix is not actual greedy argmax')
            if not math.isclose(token['logit'],row[chosen],rel_tol=1e-6,abs_tol=1e-6):raise ValueError('Continuation chosen logit differs')
            if token.get('position')!=run['prompt_token_count']+i:raise ValueError('Continuation token position differs')
            evidence.append({'step':i,'selection':token['selection'],'token_id':chosen,'argmax_token_id':argmax,'logit':float(row[chosen]),'is_eog':token['is_eog']})
    if summary.get('generated_tokens')!=len(tokens):raise ValueError('Continuation summary token count differs')
    if source_stat(path)!=stamp:raise ValueError('Continuation recording changed during verification')
    for file,binding in bindings.items():
        if source_stat(Path(file))!=binding['stat'] or sha(file)!=binding['sha256']:raise ValueError('Continuation snapshot changed during verification')
    prefix_bytes=b''.join(bytes(t['piece_bytes']) for t in tokens[:len(prefix)]);suffix_bytes=b''.join(bytes(t['piece_bytes']) for t in suffix if not t['is_eog']);full=prefix_bytes+suffix_bytes
    files=[path,logits]
    if request['tracing']:files.append(Path(str(path)+'.data.bin'))
    return {'schema':1,'method':'exact_token_prefix_continuation_v1','request':request,'source':identity,'trace_file':str(path),'run_id':run['run_id'],'native_prompt_token_ids':run['prompt_token_ids'],'forced_prefix_token_ids':prefix,'suffix_token_ids':[t['token_id'] for t in suffix],'completion':full.decode('utf-8',errors='replace'),'completion_hex':full.hex(),'prefix_hex':prefix_bytes.hex(),'suffix_hex':suffix_bytes.hex(),'token_evidence':evidence,'prediction_frames':len(frames),'unused_final_row':len(frames)>len(tokens),'stop_reason':summary['stop_reason'],'prefix_verified':True,'greedy_suffix_verified':True,'single_native_context':True,'prompt_text_extended':False,'model_files_modified':False,'activation_edits':False,'training_applied':False,'file_bindings':bindings,'scope':'Exact forced nonterminal token prefix then bounded native greedy suffix in one context. Forced tokens are not model successes. No weight/activation changes or full-answer correctness claim.'}


def _publish(path,report,verify,commit=None):
    blob=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    if len(blob)>2*1024**2:raise ValueError('Continuation receipt exceeds2MiB')
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
        verify();commit(tmp,path) if commit is not None else os.link(tmp,path)
    finally:os.unlink(tmp)


class TokenContinuations:
    def __init__(self,jobs):self.jobs=jobs;self.requests={};self.lock=threading.RLock()

    def start(self,model,prompt,token_prefix,request_id,max_suffix_tokens=64,ctx_size=512,gpu_layers=0,threads=4,tracing=True,timeout_seconds=600):
        if not isinstance(request_id,str) or not 1<=len(request_id)<=64 or any(not (c.isascii() and (c.isalnum() or c in '-_')) for c in request_id):raise ValueError('Use a request_id of1..64 ASCII letters/digits/-/_')
        if not isinstance(prompt,str) or not 1<=len(prompt.encode())<=65536:raise ValueError('Prompt must be1..65536 UTF8 bytes')
        if not isinstance(token_prefix,list) or len(token_prefix)>64 or any(type(v) is not int or v<0 for v in token_prefix):raise ValueError('Use0..64 explicit nonnegative token IDs')
        if (type(max_suffix_tokens) is not int or not 1<=max_suffix_tokens<=64 or type(ctx_size) is not int or not 16<=ctx_size<=4096 or
            type(gpu_layers) is not int or not 0<=gpu_layers<=999 or type(threads) is not int or not 1<=threads<=32 or type(tracing) is not bool or
            type(timeout_seconds) is not int or not 1<=timeout_seconds<=600 or len(token_prefix)+max_suffix_tokens>=ctx_size):raise ValueError('Invalid bounded continuation/context/backend/timeout options')
        model=Path(model).resolve(strict=True);request={'model':str(model),'prompt':prompt,'token_prefix':list(token_prefix),'max_suffix_tokens':max_suffix_tokens,'ctx_size':ctx_size,'gpu_layers':gpu_layers,'threads':threads,'tracing':tracing,'timeout_seconds':timeout_seconds,'request_id':request_id};signature=json.dumps(request,sort_keys=True)
        with self.lock:
            if request_id in self.requests:
                previous=self.requests[request_id]
                if signature!=previous['signature'] or source_stat(model)!=previous['stat'] or source_stat(Path(previous['native_file']))!=previous['native_stat']:raise ValueError('request_id already bound to different/changed inputs; use a new ID')
                result=self.jobs.status(previous['job_id']);continuation=result['continuation']
                if continuation['state']=='completed' and sha(continuation['receipt_file'])!=continuation['receipt_sha256']:raise ValueError('Cached continuation receipt changed; do not restart implicitly')
                result['continuation_retry']=True;return result
            if len(self.requests)>=1000:raise ValueError('Continuation request limit reached')
            with self.jobs.lock:
                if any(j['process'].poll() is None for j in self.jobs.jobs.values()):raise ValueError('Another trace is running')
            stamp=source_stat(model)
            if model.stat().st_size>4*1024**3:raise ValueError('Continuation source exceeds4GiB')
            with GGUF(model) as m:
                arch=m._meta_scalar('general.architecture');layers=m._meta_scalar(str(arch)+'.block_count');entry=m._meta_by_key.get('tokenizer.ggml.tokens',{}).get('value',{});vocab=entry.get('length') if isinstance(entry,dict) else None
                if arch not in ('llama','qwen2') or not m.validate()['complete'] or type(layers) is not int or not 1<=layers<=128 or type(vocab) is not int or not 2<=vocab<=262144:raise ValueError('Use complete dense Llama/Qwen2 with bounded vocabulary')
                terminal={m._meta_scalar('tokenizer.ggml.'+kind+'_token_id') for kind in ('eos','eot','eom')}
                if any(v>=vocab or v in terminal for v in token_prefix):raise ValueError('Prefix IDs must be inside vocabulary and nonterminal')
                tokenizer=m.tokenizer_fingerprint()
            rows=len(token_prefix)+max_suffix_tokens+1
            if rows*vocab*4>64*1024**2:raise ValueError('Continuation logits would exceed64MiB; reduce prefix/suffix budget')
            capture=16*1024**2 if tracing else 0
            if shutil.disk_usage(self.jobs.work).free<rows*vocab*4+capture+32*1024**2+160*1024**2:raise ValueError('Insufficient space for all continuation artifacts plus160MiB reserve')
            executable=shutil.which(self.jobs.native) if self.jobs.native else None
            if not executable:raise ValueError('Native tracer not configured or executable')
            binary=Path(executable).resolve();binary_stat=source_stat(binary)
            identity={'file':str(model),'stat':stamp,'sha256':sha(model),'vocab':vocab,'tokenizer_sha256':tokenizer,'native_binary':{'file':str(binary),'stat':binary_stat,'sha256':sha(binary)}}
            if source_stat(binary)!=binary_stat:raise ValueError('Native tracer changed during preflight')
            if source_stat(model)!=stamp:raise ValueError('Continuation source changed during preflight')
            state=self.jobs.start(model,prompt,interactive=True,breakpoints=[],save_logits=True,stop_at_eog=True,timeout_seconds=timeout_seconds,n_predict=len(token_prefix)+max_suffix_tokens,ctx_size=ctx_size,gpu_layers=gpu_layers,threads=threads,filters=[f'ffn_inp-{layers-1}',f'ffn_swiglu-{layers-1}',f'ffn_out-{layers-1}',f'l_out-{layers-1}','result_norm'],max_events=1024,max_tensor_bytes=65536,max_total_bytes=16*1024**2,save_tensor_data=tracing,no_trace=not tracing)
            job_id=state['job_id'];owner=object()
            with self.jobs.lock:
                job=self.jobs._job(job_id);job['_continuation_owner']=owner;job['continuation']={'state':'running','phase':'prefill','request_id':request_id,'prefix_length':len(token_prefix),'max_suffix_tokens':max_suffix_tokens,'native_tokens_confirmed':0,'commands_submitted':0}
            self.requests[request_id]={'signature':signature,'stat':stamp,'job_id':job_id,'native_file':str(binary),'native_stat':binary_stat}
            threading.Thread(target=self._drive,args=(job_id,owner,request,identity),daemon=True).start();result=self.jobs.status(job_id);result['continuation_retry']=False;return result

    def _drive(self,job_id,owner,request,identity):
        try:
            sent=0;prefix=request['token_prefix'];total=len(prefix)+request['max_suffix_tokens']
            while True:
                state=self.jobs.status(job_id)
                if state['state'] not in ('running','paused'):
                    if state['state']!='completed':raise ValueError('Native continuation ended: '+state['state'])
                    break
                ready=state.get('debug') or {}
                if state['state']=='paused':
                    if ready.get('pause_kind')!='token' or ready.get('step')!=sent or sent>=total:raise ValueError('Unexpected managed token pause/order')
                    with self.jobs.lock:self.jobs._job(job_id)['continuation'].update(phase='forced_prefix' if sent<len(prefix) else 'greedy_suffix',native_tokens_confirmed=sent)
                    self.jobs.step(job_id,sent,prefix[sent] if sent<len(prefix) else None,_owner=owner);sent+=1
                    with self.jobs.lock:self.jobs._job(job_id)['continuation']['commands_submitted']=sent
                else:time.sleep(.005)
            with self.jobs.lock:self.jobs._job(job_id)['continuation']['phase']='verifying'
            report=verify_recording(state['trace_path'],request,identity)
            with self.jobs.lock:
                job=self.jobs._job(job_id);report['native_pid']=job['process'].pid;report['native_command']=list(job['process'].args);report['submitted_command_count']=len(job.get('command_receipts',{}))
            if report['submitted_command_count']!=len(report['token_evidence']) or report['native_command'][report['native_command'].index('--prompt')+1]!=request['prompt']:raise ValueError('Continuation command count or original prompt differs')
            def verify():
                with self.jobs.lock:
                    if self.jobs._job(job_id).get('_continuation_cancel_requested'):raise ValueError('Continuation cancelled before publication')
                if source_stat(Path(identity['file']))!=identity['stat'] or sha(identity['file'])!=identity['sha256']:raise ValueError('Continuation model changed before publication')
                binary=identity['native_binary']
                if source_stat(Path(binary['file']))!=binary['stat'] or sha(binary['file'])!=binary['sha256']:raise ValueError('Continuation native binary changed before publication')
                for file,binding in report['file_bindings'].items():
                    if source_stat(Path(file))!=binding['stat'] or sha(file)!=binding['sha256']:raise ValueError('Continuation snapshot changed before publication')
            receipt=self.jobs.work/(job_id+'-token-continuation.json');report['receipt_file']=str(receipt)
            def commit(tmp,path):
                with self.jobs.lock:
                    job=self.jobs._job(job_id)
                    if job.get('_continuation_cancel_requested'):raise ValueError('Continuation cancelled before atomic publication')
                    os.link(tmp,path)
                    job['continuation'].update(state='completed',phase='completed',receipt_file=str(receipt),receipt_sha256=sha(receipt),prefix_verified=True,greedy_suffix_verified=True,suffix_token_ids=report['suffix_token_ids'],completion_preview=report['completion'][:4096],completion_truncated=len(report['completion'])>4096,native_tokens_confirmed=len(report['token_evidence']))
            _publish(receipt,report,verify,commit)
        except Exception as exc:
            with self.jobs.lock:reason=self.jobs._job(job_id).get('_continuation_cancel_requested')
            self.jobs.cancel(job_id,reason='continuation_failed')
            with self.jobs.lock:self.jobs._job(job_id)['continuation'].update(state='cancelled' if reason=='cancelled' else 'failed',phase='ended',error=str(exc))
