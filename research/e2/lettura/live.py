"""Run the frozen rule in the existing interactive debugger. No task record reaches live()."""
import argparse
import base64
import json
from pathlib import Path
import select
import struct
import subprocess
import tempfile

from ..backward import dictionary
from ..design import HERE, END, BACKENDS, digest, insist, sha
from ..lab import BASE, LAB, W, Worker, preflight, read, save
from ..seal import SEALED, verify_seal
from ..trace import NATIVE
from .design import ROOT, CODES, partitions, tasks
from .policy import decide, readout

ADAPTER = SEALED/'trained.gguf'
DEST = LAB/'lettura'


def frozen():
    cfg = read(ROOT/'frozen.json')
    header = preflight()
    insist(cfg['seal']==verify_seal() and cfg['closure']==sha(HERE/'closure.json') and
           cfg['trace']==sha(NATIVE) and cfg['tasks']==partitions() and
           all(sha(ROOT/f)==key for f,key in cfg['files'].items()) and
           all(cfg[k]==v for k,v in header.items()) and cfg['params']['adapter']==sha(ADAPTER), 'frozen files')
    return cfg['params']


def live(prompt, backend, params, mode):
    """Stop at a single comparison. Either run the probe directly or record the other branch."""
    insist(mode in ('flip','probe','greedy') and backend in BACKENDS, 'mode')
    gpu = backend=='metal'
    with tempfile.TemporaryDirectory(dir=LAB,prefix='readout-') as name:
        tmp = Path(name)
        log = tmp/'events.jsonl'
        states = tmp/'events.jsonl.data.bin'
        args = [NATIVE,'--model',BASE,'--lora',ADAPTER,'--prompt',prompt,'--n-predict','64',
                '--interactive','--stop-at-eog','--filter','kqv_out-14','--max-events','80',
                '--save-tensor-data','--max-tensor-bytes','2097152','--max-total-bytes','4194304',
                '--samples','0','--ctx-size','512','--threads','4','--gpu-layers','99' if gpu else '0',
                '--output',log]
        observations = []
        winners = []
        generated = []
        selected = None
        with (tmp/'stderr').open('w+b') as err, subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                for step in range(65):
                    insist(select.select([proc.stdout],[],[],120)[0], 'native timeout')
                    line = proc.stdout.readline()
                    if not line:
                        break
                    event = json.loads(line)
                    if step==0:
                        chunks = (event['next_position']+63)//64
                    insist(event['event']=='debug_ready' and event['pause_kind']=='token' and
                           event['step']==step==event['pause_id'] and event['tensor_events']==step+chunks
                           and event['captured_bytes']==W*4*event['next_position'], 'unaligned activation')
                    if step==64:
                        insist(not event['can_step'], 'token budget')
                        break
                    winner = event['top_tokens'][0]['token_id']
                    winners.append(winner)
                    if selected is None and step>0 and winner in CODES:
                        with states.open('rb') as f:
                            f.seek(event['captured_bytes']-4*W)
                            data = f.read(4*W)
                        gate, rule = readout(struct.unpack('<896f',data), params)
                        selected = decide(step,winner,gate,rule)
                        observations.append(dict(step=step,gate=gate,rule=rule,state=base64.b64encode(data).decode()))
                        if selected is not None:
                            selected = dict(step=step,**selected)
                    chosen = selected[mode] if selected and selected['step']==step else winner
                    generated.append(chosen)
                    proc.stdin.write((str(chosen) if winner!=chosen else 'next').encode()+b'\n')
                    proc.stdin.flush()
                insist(proc.wait(timeout=45)==0, 'tracer failed')
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                err.seek(0)
                print(err.read()[-700:].decode(errors='replace'),flush=True)
                raise
        events = [json.loads(row) for row in log.read_bytes().splitlines()]
        header = events[0]
        tensors = [e for e in events if e['event']=='tensor']
        tokens = [e for e in events if e['event']=='token']
        insist(events[-1]['status']=='completed' and len(header['adapter_files'])==1 and
               header['tracing_enabled'] and header['interactive'] and header['stop_at_eog'], 'missing trace')
        offload = any(b['type'].startswith('MTL') and b['model_bytes']>0 for b in events[-2]['runtime_buffers'])
        insist(offload==gpu and header['gpu_layers_requested']==(99 if gpu else 0), 'wrong hardware')
        offset = 0
        prompt_n = len(header['prompt_token_ids'])
        insist(header['batch_size']==header['ubatch_size']==64 and
               len(tensors)==chunks+len(tokens)-int(tokens[-1]['is_eog']), 'unexpected prefill')
        for i,t in enumerate(tensors):
            n = min(64,prompt_n-64*i) if i<chunks else 1
            insist(t['name']=='kqv_out-14' and t['shape']==[W,n,1,1] and t['dtype']=='f32' and
                   t['data_offset_bytes']==offset and not t['capture_partial'] and t['captured_bytes']==W*4*n,
                   'bad activation path')
            offset += W*4*n
        insist(offset==states.stat().st_size and [t['token_id'] for t in tokens]==generated and
               0<len(tokens)<=64 and (tokens[-1]['is_eog'] or len(tokens)==64), 'incomplete output')
        return dict(prompt_ids=digest(header['prompt_token_ids']),observations=observations,selected=selected,
                    generated=generated, winners=winners, ended=tokens[-1]['is_eog'],
                    text=b''.join(bytes(t['piece_bytes']) for t in tokens if not t['is_eog']).decode('utf8','replace'),
                    trace_hash=sha(states))


def collect(prompt, runner, params, backend, check):
    first = runner.free(prompt)
    original = [f['top'] for f in first['frames']]
    alt = live(prompt,backend,params,'flip')
    choice = alt['selected']
    # gguf-trace uses prefill chunks of 64 whereas gguf-e2 uses 512. The policy
    # and its controls must run with exactly the same chunking on both branches.
    control = live(prompt,backend,params,'greedy') if choice else alt
    shared = len(control['generated']) if choice is None else choice['step']+1
    insist(control['prompt_ids']==alt['prompt_ids']==digest(first['input_ids']) and
           control['generated']==control['winners'] and control['winners'][:shared]==alt['winners'][:shared]
           and control['selected']==choice and control['observations']==alt['observations'],
           'changed greedy decisions on identical inputs')
    greedy = {k:control[k] for k in ('generated','ended','text','trace_hash')}
    row = dict(prompt=digest(prompt),greedy=greedy,alternate=alt,original=original)
    if check:
        direct = live(prompt,backend,params,'probe')
        use_alternate = choice is not None and choice['probe']!=choice['greedy']
        reference = alt if use_alternate else greedy
        insist(choice==direct['selected'] and direct['observations']==alt['observations']
               and all(reference[k]==direct[k] for k in ('generated','ended','text')), 'online policy mismatch')
        row['online'] = dict(generated=direct['generated'], trace_hash=direct['trace_hash'])
    return row


def run(split, backend):
    params = frozen()
    inputs = tasks(split)
    folder = DEST/backend/split
    folder.mkdir(parents=True,exist_ok=True)
    tag = dict(split=split,backend=backend,frozen=sha(ROOT/'frozen.json'),source=sha(__file__))
    if not (folder/'header.json').exists():
        save(folder/'header.json',tag)
    insist(read(folder/'header.json')==tag, 'cannot mix runs')
    previous = read(HERE/'runs'/f'{backend}-trained.json')['rows'] if split=='old' else None
    rows = []
    with Worker(backend,adapter=ADAPTER) as runner:
        for i,v in enumerate(inputs):
            f = folder/(v['id']+'.json')
            if not f.exists():
                result = collect(v['prompt'],runner,params,backend,split=='new' and i<10)
                save(f,dict(id=v['id'],registration=tag['frozen'],**result))
            row = read(f)
            insist(row['id']==v['id'] and row['prompt']==digest(v['prompt']) and
                   row['registration']==tag['frozen'],'different case')
            if previous is not None:
                insist(previous[i]['id']==row['id'] and previous[i]['generated']==row['original'],
                       'E2 reference drift')
            rows.append(row)
            if (i+1)%8==0:
                print(split,backend,i+1,'/',len(inputs),flush=True)
    used = set(CODES)|{END}
    for r in rows:
        used.update(r['original'])
        for branch in ('greedy','alternate'):
            used.update(r[branch]['generated'])
    pieces = dictionary(used)
    insist(all(pieces[k]==v for k,v in CODES.items()), 'operator vocabulary')
    dst = ROOT/f'{split}-{backend}.json'
    result = dict(tag,device=runner.info,pieces={str(k):v.hex() for k,v in pieces.items()},rows=rows)
    if not dst.exists():
        save(dst,result)
    insist(read(dst)==result,'previous release differs')
    print(sha(dst),flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('split',choices=['old','new'])
    a.add_argument('backend',choices=BACKENDS)
    args = a.parse_args()
    run(args.split,args.backend)
