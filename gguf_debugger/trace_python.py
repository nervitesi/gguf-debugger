"""Bounded function evidence tied to a completed native greedy recording.

Verifies saved logits, vocabulary-derived bytes and the supplied prompt suffix.
No inference, exec/eval, training or native-runtime attestation is performed.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from .ffn_contrast import _bindings
from .logits import _read_row
from .provenance import source_stat
from .python_cases import evaluate_python_cases
from .reader import GGUF
from .token_continuation import _publish
from .traces import iter_events
from .last_ffn import sha

# Text-recognized EOG tokens in the pinned llama.cpp vocabulary implementation.
# Only explicit GGUF eos/eot/eom/fim IDs and these names are accepted here.
_EOG_NAMES=frozenset(('<|eot_id|>','<|eot|>','<|im_end|>','<|end|>','<|return|>','<|call|>','<|flush|>','<|calls|>',
    '<end_of_turn>','<|endoftext|>','</s>','<|eom_id|>','<EOT>','_<EOT>','[EOT]','[EOS]','<|end_of_text|>',
    '<end_of_utterance>','<eos>','<turn|>','<|tool_response>','<｜end▁of▁sentence｜>','[e~[','<|ifm|im_end|>'))


def _integer(v,low,high):return type(v) is int and low<=v<=high


def _byte_decoder():
    direct=list(range(33,127))+list(range(161,173))+list(range(174,256));codes={v:v for v in direct};extra=0
    for v in range(256):
        if v not in codes:codes[v]=256+extra;extra+=1
    return {chr(code):byte for byte,code in codes.items()}


def _piece(text,kind,model,decoder):
    if kind in (2,3,4) or text in _EOG_NAMES:return text.encode('utf-8')
    if kind==5:return b''
    if kind==6:
        if not re.fullmatch(r'<0x[0-9A-Fa-f]{2}>',text):raise ValueError('Unsupported byte token spelling')
        return bytes([int(text[3:5],16)])
    if kind!=1:raise ValueError('Unsupported token type')
    if model=='llama':return text.replace('\u2581',' ').encode('utf-8')
    try:return bytes(decoder[c] for c in text)
    except KeyError as exc:raise ValueError('Unsupported BPE byte encoding') from exc


def _vocabulary(model,source,wanted,vocab):
    tokenizer=model._meta_scalar('tokenizer.ggml.model');pre=model._meta_scalar('tokenizer.ggml.pre')
    if tokenizer not in ('llama','gpt2') or (tokenizer=='gpt2' and pre not in (None,'default','gpt-2','gpt2','qwen2')):
        raise ValueError('Use explicit SPM or standard GPT2/Qwen2 byte-BPE vocabulary')
    ranges=model.metadata_value_ranges();tokens=ranges.get('tokenizer.ggml.tokens');types=ranges.get('tokenizer.ggml.token_type')
    if not tokens or not types or tokens[0]!=9 or types[0]!=9 or tokens[2]-tokens[1]>32*1024**2 or types[2]-types[1]>2*1024**2:
        raise ValueError('Bounded explicit token/type arrays required')
    if not _integer(model._meta_scalar('tokenizer.ggml.eos_token_id'),0,vocab-1):
        raise ValueError('Explicit EOS token ID required; native tokenizer defaults are not assumed')
    terminal={model._meta_scalar('tokenizer.ggml.'+k+'_token_id') for k in ('eos','eot','eom','fim_pad','fim_rep','fim_sep')}
    terminal={t for t in terminal if _integer(t,0,vocab-1)};found={};decoder=_byte_decoder()
    # Reject families whose global vocabulary markers override normal/EOG types.
    # Those pinned-native exceptions are outside the standard decoder contract.
    markers={b'<|return|>',b'<|call|>',b'<|calls|>',b'<|flush|>',b'<|tool_response>',b'<|plamo:eos|>',b'<rfl:parameter name=\"'}
    marker_lengths={len(t) for t in markers}
    with source.open('rb') as f:
        f.seek(types[1]);kind,count=struct.unpack('<IQ',f.read(12))
        if kind!=5 or count!=vocab or types[2]-types[1]!=12+4*vocab:raise ValueError('Token type array differs from vocabulary')
        raw_types=f.read(4*vocab);f.seek(tokens[1]);kind,count=struct.unpack('<IQ',f.read(12))
        if kind!=8 or count!=vocab:raise ValueError('Token string array differs from vocabulary')
        for i in range(vocab):
            if f.tell()+8>tokens[2]:raise ValueError('Truncated token vocabulary')
            n=struct.unpack('<Q',f.read(8))[0]
            if n>8192 or f.tell()+n>tokens[2]:raise ValueError('Token text exceeds bounded vocabulary')
            raw=f.read(n) if i in wanted or n in marker_lengths else None
            if raw in markers:raise ValueError('Unsupported vocabulary-wide EOG overrides')
            if i in wanted:
                text=raw.decode('utf-8');t=struct.unpack_from('<i',raw_types,4*i)[0]
                found[i]=_piece(text,t,tokenizer,decoder)
                if text in _EOG_NAMES:terminal.add(i)
            elif raw is None:f.seek(n,1)
        if f.tell()!=tokens[2] or set(found)!=wanted:raise ValueError('Vocabulary layout or selected token IDs differ')
    return found,terminal,tokenizer


def evaluate_trace_cases(trace_file,prefix,function_name,arguments,examples,allowed,*,reference_next_token_id=None,output=None):
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):raise FileExistsError('Use a new function evidence path')
    if not isinstance(prefix,str) or not isinstance(function_name,str) or not prefix.startswith('def '+function_name+'('):
        raise ValueError('Supply the actual function header and any provided partial return prefix')
    if len(json.dumps({'prefix':prefix,'arguments':arguments,'examples':examples},allow_nan=False).encode())>65536:
        raise ValueError('Function inputs exceed64KiB')
    evaluate_python_cases(prefix,'',function_name,arguments,examples)  # validate bounded user inputs, never execute source
    path=allowed(trace_file);trace_stamp=source_stat(path)
    if path.stat().st_size>8*1024**2:raise ValueError('Trace exceeds8MiB')
    blob=path.read_bytes()
    if not blob.endswith(b'\n'):raise ValueError('Incomplete native recording')
    events=list(iter_events(path,max_scan_bytes=8*1024**2))
    if not 3<=len(events)<=4096 or events[0].get('event')!='run' or events[-1].get('event')!='summary':raise ValueError('Completed bounded native recording required')
    run=events[0];summary=events[-1]
    if (summary.get('status')!='completed' or run.get('interactive') or run.get('replay_token_ids') or run.get('adapter_files') or
        run.get('gate_key_execution') or run.get('gate_key_activation') or run.get('compact_path_execution') or run.get('path_guard_enabled') or
        run.get('sampling')!='greedy_argmax' or not _integer(run.get('n_predict'),1,64) or
        any(e.get('event') in ('debug_edit','debug_modify','debug_edit_skipped','run') for e in events[1:])):
        raise ValueError('Use passive single-model unedited free greedy generation with1..64 tokens')
    sources=run.get('source_files');prompt=run.get('prompt_token_ids');vocab=run.get('tokenizer',{}).get('vocab_size')
    if not isinstance(sources,list) or len(sources)!=1 or not isinstance(sources[0],dict) or not _integer(vocab,2,262144):raise ValueError('Single source and bounded vocabulary required')
    source=allowed(sources[0]['path'])
    if source.stat().st_size>4*1024**3 or source_stat(source)!=sources[0].get('stat') or source.stat().st_size!=sources[0].get('size_bytes'):
        raise ValueError('Source model identity changed or exceeds4GiB')
    if (not isinstance(prompt,list) or not 1<=len(prompt)<=4096 or any(not _integer(t,0,vocab-1) for t in prompt) or
        not _integer(run.get('prompt_token_count'),len(prompt),len(prompt)) or not _integer(run.get('ctx_size'),len(prompt),4096)):
        raise ValueError('Invalid recorded prompt/context token IDs')
    if reference_next_token_id is not None and not _integer(reference_next_token_id,0,vocab-1):raise ValueError('Invalid reference next-token ID')
    logits_original=str(path)+'.logits.bin';logits=allowed(logits_original)
    if Path(logits_original).is_symlink() or run.get('logits_file')!=Path(logits_original).name or run.get('tensor_data_byte_order') not in ('little','big'):
        raise ValueError('Canonical non-symlink logits sidecar required')
    tokens=[e for e in events if e.get('event')=='token'];frames=[e for e in events if e.get('event')=='logits']
    if not 1<=len(tokens)<=run['n_predict'] or len(frames)!=len(tokens) or len(tokens)*vocab*4>64*1024**2 or logits.stat().st_size!=len(tokens)*vocab*4:
        raise ValueError('Generated tokens and complete bounded logit rows differ')
    if any(not _integer(t.get('token_id'),0,vocab-1) for t in tokens):raise ValueError('Token ID outside vocabulary')
    bindings=_bindings([path,logits,source]);sizes={f:Path(f).stat().st_size for f in bindings}
    if bindings[str(path)]['stat']!=trace_stamp or bindings[str(path)]['sha256']!=hashlib.sha256(blob).hexdigest():raise ValueError('Trace changed while binding')
    aliases=[(trace_file,str(path)),(sources[0]['path'],str(source)),(logits_original,str(logits))]
    with GGUF(source) as model:
        if not model.validate()['complete']:raise ValueError('Complete GGUF source required')
        count=model._meta_by_key.get('tokenizer.ggml.tokens',{}).get('value',{}).get('length')
        if count!=vocab:raise ValueError('Recorded vocabulary differs from model')
        pieces,terminal,tokenizer=_vocabulary(model,source,set(prompt)|{t['token_id'] for t in tokens},vocab)
        tokenizer_sha=model.tokenizer_fingerprint()
    if run['tokenizer'].get('model')!=tokenizer:raise ValueError('Recorded tokenizer kind differs from model')
    if sum(len(pieces[t]) for t in prompt)>65536:raise ValueError('Recorded prompt exceeds64KiB')
    prompt_bytes=b''.join(pieces[t] for t in prompt)
    if len(prompt_bytes)>65536 or not prompt_bytes.endswith(prefix.encode('utf-8')):raise ValueError('Provided partial function prefix differs from recorded prompt suffix')
    proof=[];completion=[];ended=False;total_bytes=0
    with logits.open('rb') as f:
        for i,(token,frame) in enumerate(zip(tokens,frames)):
            chosen=token['token_id'];eog=chosen in terminal
            if (ended or type(token.get('is_eog')) is not bool or token['is_eog']!=eog or token.get('selection') not in (None,'greedy') or
                token.get('phase')!='generation' or not _integer(token.get('position'),len(prompt)+i,len(prompt)+i)):raise ValueError('Token selection/position/EOG metadata differs')
            data=token.get('piece_bytes')
            if not isinstance(data,list) or any(not _integer(b,0,255) for b in data) or bytes(data)!=pieces[chosen]:raise ValueError('Recorded token bytes differ from GGUF vocabulary')
            expected={'phase':'prefill' if i==0 else 'decode','input_position':len(prompt)-1+i,
                'input_token_id':prompt[-1] if i==0 else tokens[i-1]['token_id'],'offset_bytes':i*vocab*4,'vocab_size':vocab}
            if any(type(frame.get(k)) is not type(v) or frame[k]!=v for k,v in expected.items()):raise ValueError('Logit row differs from actual input sequence')
            row=_read_row(f,vocab,run['tensor_data_byte_order'])
            if not all(math.isfinite(v) for v in row):raise ValueError('Nonfinite saved logits')
            winner=max(range(vocab),key=row.__getitem__)
            if chosen!=winner or type(token.get('logit')) not in (int,float) or not math.isfinite(token['logit']) or not math.isclose(token['logit'],row[chosen],rel_tol=1e-6,abs_tol=1e-6):raise ValueError('Recorded generation is not saved-logit greedy argmax')
            proof.append({'prediction_step':i,'token_id':chosen,'logit':float(row[chosen]),'is_eog':eog})
            ended=eog
            if not eog:completion.append(pieces[chosen]);total_bytes+=len(pieces[chosen])
            if total_bytes+len(prefix.encode())>16384:raise ValueError('Recorded function text exceeds16KiB')
    stop=summary.get('stop_reason')
    if (not _integer(summary.get('generated_tokens'),len(tokens),len(tokens)) or not _integer(summary.get('replayed_tokens'),0,0) or
        stop not in ('eog','token_limit') or (stop=='eog')!=ended or (stop=='token_limit' and len(tokens)!=run['n_predict'])):
        raise ValueError('Recorded completion termination/budget differs')
    raw=b''.join(completion)
    try:text=raw.decode('utf-8')
    except UnicodeDecodeError as exc:raise ValueError('Completion is not valid UTF8 Python text') from exc
    evaluation=evaluate_python_cases(prefix,text,function_name,arguments,examples)
    def final_verify():
        for original,resolved in aliases:
            if str(allowed(original))!=resolved:raise ValueError('Function witness input resolution changed')
        for file,identity in bindings.items():
            current=allowed(file)
            if source_stat(current)!=identity['stat'] or current.stat().st_size!=sizes[file] or sha(current)!=identity['sha256'] or source_stat(current)!=identity['stat']:
                raise ValueError('Function witness source/snapshot changed')
        for original,resolved in aliases:
            if str(allowed(original))!=resolved:raise ValueError('Function witness input resolution changed')
        for file,identity in bindings.items():
            if source_stat(allowed(file))!=identity['stat']:raise ValueError('Function witness dependency changed before publication')
    final_verify();known=evaluation['status']!='unsupported';failed=evaluation['status'] in ('logic_failure','invalid_python')
    result={'schema':1,'method':'native_trace_bound_python_function_cases_v1','trace_file':str(path),'run_id':run.get('run_id'),
        'source':str(source),'source_sha256':bindings[str(source)]['sha256'],'tokenizer_sha256':tokenizer_sha,
        'provided_prefix':prefix,'completion':text,'completion_hex':raw.hex(),'function_name':function_name,'arguments':arguments,'declared_examples':examples,'evaluation':evaluation,
        'confirmed_function_failure_within_recorded_budget':failed,'all_declared_examples_passed':evaluation['status']=='pass' if known else None,
        'reference_next_token_id':reference_next_token_id,'reference_next_token_match':tokens[0]['token_id']==reference_next_token_id if reference_next_token_id is not None else None,
        'reference_token_match_is_not_a_function_proof':True,'prefix_verified_against_recorded_prompt_tokens':True,'token_bytes_verified_against_GGUF':True,
        'saved_logits_greedy_consistency_verified':True,'prediction_frames':len(frames),'token_evidence':proof,'stop_reason':stop,'ended_on_EOG':ended,
        'file_bindings':bindings,'source_arithmetic_verified':False,'native_runtime_attested':False,'tensor_sidecars_read':False,
        'new_native_execution':False,'new_weight_plan':False,'model_files_modified':False,'training_applied':False,'full_output_formatting_verified':False,
        'scope':'Recorded passive greedy completion plus supplied prefilled function prefix and declared examples only. Greedy/vocabulary/file consistency, not independent native execution attestation or source arithmetic. Unsupported remains unknown; invalid Python is a failure within this generation budget. No whole-formatting, general correctness, semantic first-error-token or weight-repair guarantee.'}
    if output is not None:
        path_out=Path(output).absolute();result['function_evidence_file']=str(path_out);_publish(path_out,result,final_verify)
    return result
