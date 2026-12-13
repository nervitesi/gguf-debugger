"""Independent gguf-trace path for reverse measurement and tracing controls."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np

from .design import HERE, cases, digest, insist, sha
from .lab import BASE, LAB, ROOT, W, V, preflight, read, save
from .seal import SEALED, verify_seal

NATIVE = ROOT/'build/bin/gguf-trace'
INVERSE = LAB/'inverse'
LAYER = 14
X, Y = f'kqv_out-{LAYER}',f'ffn_inp-{LAYER}'


def capture(v, root, backend, adapters, detailed):
    root.mkdir(exist_ok=True,parents=True)
    file = root/(v['id']+'.jsonl')
    count = 99 if backend=='metal' else 0
    args = [NATIVE,'--model',BASE,'--output',file,'--prompt',v['prompt'],'--replay-text',v['ref'],
            '--gpu-layers',str(count),'--threads','4','--ctx-size','512','--max-events','2000',
            '--max-tensor-bytes','2097152','--max-total-bytes','67108864','--samples','0',
            '--save-tensor-data','--filter',X,'--filter',Y]
    for adapter in adapters:
        args += ['--lora',adapter]
    if detailed:
        args += ['--filter','l_out-','--filter','result_norm','--save-logits']
    else:
        args += ['--no-replay-compare']
    receipt = file.with_suffix('.receipt')
    ext = ['','.data.bin']+(['.logits.bin'] if detailed else [])
    files = [Path(str(file)+suffix) for suffix in ext]
    request = dict(task=digest(v),backend=backend,adapters=[sha(a) for a in adapters],detailed=detailed)
    if not receipt.exists():
        p=subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=240)
        insist(p.returncode==0,p.stderr[-1000:].decode(errors='replace'))
        save(receipt,dict(request,files=[sha(f) for f in files]))
    insist(read(receipt)==dict(request,files=[sha(f) for f in files]),'different inputs or trace')
    events = [json.loads(line) for line in file.read_bytes().splitlines()]
    run = events[0]
    insist(run['event']=='run' and run['gpu_layers_requested']==count and events[-1]['status']=='completed'
           and len(run['adapter_files'])==len(adapters), 'truncated trace')
    if count:
        buffers = events[-2]['runtime_buffers']
        insist(any(b['type'].startswith('MTL') and b['model_bytes']>0 for b in buffers),'no actual Metal offload')
    data = files[1].read_bytes()
    states = defaultdict(list)
    for e in events:
        if e['event']!='tensor':
            continue
        name = e['name']
        if name not in (X,Y,'result_norm') and not name.startswith('l_out-'):
            continue
        n = e['shape'][1]
        insist(e['dtype']=='f32' and not e['capture_partial'] and e['shape']==[W,n,1,1]
               and e['captured_bytes']==4*n*W,'unexpected trace layout')
        if name in (X,Y):
            insist(e['token_position_end_exclusive']-e['token_position_start']==n and
                   e['token_position_start']==sum(len(block) for block in states[name]),'incomplete row sequence')
        block = np.frombuffer(data,'<f4',n*W,e['data_offset_bytes']).reshape(n,W)
        states[name].append(block)
    positions = run['prompt_token_count']+len(run['replay_token_ids'])
    result = {k:np.concatenate(parts) for k,parts in states.items()}
    insist(result[X].shape==result[Y].shape==(positions,W) and all(np.isfinite(v).all() for v in result.values()),
           'missing/nonfinite states')
    result.update(tokens=run['prompt_token_ids']+run['replay_token_ids'], prompt_n=run['prompt_token_count'],
                  receipt=sha(receipt))
    if detailed:
        z = np.fromfile(files[2],'<f4').reshape(-1,V)
        compares = [e for e in events if e['event'] in ('prefill_logits_comparison','decode_logits_comparison')]
        insist(len(z)==len(compares)==len(run['replay_token_ids'])+1 and np.isfinite(z).all(), 'row count')
        insist(all(c['finite_pairs']==V and c['observed_argmax_token_id']==int(t.argmax())
                   for c,t in zip(compares,z)), 'trace checksum')
        result.update(logits=z,trace_error=max(c['max_absolute_difference'] for c in compares),
                      trace_top_changes=sum(c['baseline_argmax_token_id']!=c['observed_argmax_token_id']
                                            for c in compares),trace_rows=len(z))
    return result


def sources():
    header = dict(preflight(),sealed=verify_seal(),trace=sha(NATIVE),program=sha(__file__))
    insist(read(HERE/'dev-cpu.json')['layer']==LAYER, 'unexpected layer')
    dest = INVERSE/'fit'
    if not (dest/'header.json').exists():
        save(dest/'header.json',header)
    insist(header==read(dest/'header.json'), 'changed backend')
    receipt = {}
    for i,v in enumerate(cases('fit')):
        before = capture(v,dest/'before','cpu',[],False)
        after = capture(v,dest/'after','cpu',[SEALED/'trained.gguf'],False)
        insist(before['tokens']==after['tokens'] and np.array_equal(before[X],after[X]),
               'different input before first LoRA operation')
        receipt[v['id']] = [before['receipt'],after['receipt']]
        if (i+1)%8==0:
            print('recorded', i+1, '/ 112 pairs',flush=True)
    save(dest/'receipt.json',dict(header,files=receipt))


if __name__ == '__main__':
    sources()
