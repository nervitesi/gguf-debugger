"""Independent free and forced continuations. A completed sample is never replaced."""
import argparse
import hashlib

import numpy as np

from .design import HERE, BACKENDS, METHODS, ARMS, MODEL, ORIGINAL, cases, digest, example, insist, sha
from .factors import POOL
from .lab import BASE, CLEAN, LAB, V, Worker, gap, preflight, read, save
from .score import assess, selection, totals

DEV_NAMES = ('v134',) + tuple(f'{k}-{i}' for k in METHODS for i in range(3))


def sample(w, v, keep_logits):
    # No reference token, gold label or family passed to the free-generation worker.
    answer = w.free(v['prompt'])
    generated = [x['top'] for x in answer['frames']]
    out = dict(id=v['id'],text=answer['text'],generated=generated,ended=answer['eog'],
               prompt_tokens=len(answer['input_ids']),gate=answer['gate'])
    out['grade'] = assess(v,out['text'],out['ended'])
    out['exact'] = out['text']==v['ref'] and out['ended']
    data = None
    if v['family']!='guard':
        fixed,z = w.fork(v,logits=keep_logits)
        insist(fixed['input_ids']==answer['input_ids'], 'different prompt')
        last = fixed['frames'][-1]
        left = fixed['replay']
        top = [x['top'] for x in fixed['frames']]
        out.update(left=left,operators=fixed['ids'],forced=top,le=last['le'],lt=last['lt'],
                   gap=gap(last),correct=last['top']==fixed['ids'][v['side']],
                   prefix=generated[:len(left)]==left,fixed_gate=fixed['gate'])
        for i,k in enumerate(top):
            if i>=len(generated) or generated[:i]!=left[:i]:
                break
            insist(generated[i]==k,'free and forced differ on common input')
        if keep_logits:
            data=z.reshape(len(top),V)
            insist(data.argmax(1).tolist()==top, 'logit winners')
            insist(float(data[-1,fixed['ids'][0]])==last['le'] and
                   float(data[-1,fixed['ids'][1]])==last['lt'], 'native margins')
            out['logits_sha256']=hashlib.sha256(data.tobytes()).hexdigest()
    return out, data


def tasks_for(split, arm):
    tasks = cases(split)
    if arm=='example':
        tasks = [dict(x,prompt=example(x)) for x in tasks if x['family']!='guard']
    return tasks


def evaluate(split,backend,arm,header):
    tasks = tasks_for(split,arm)
    folder = LAB/split/backend/arm
    folder.mkdir(parents=True,exist_ok=True)
    mode = 'gate' if arm.endswith('_gate') else 'plain'
    adapter = None
    if arm not in ('v134','original','example'):
        if split=='dev':
            adapter = POOL/(arm+'.gguf')
            cand = read(POOL/(arm+'.json'))
            insist(cand['sha256']==sha(adapter)==read(HERE/(arm.split('-')[0]+'-fit.json'))['candidates'][arm]['sha256'],
                   'candidate changed')
        else:
            adapter = LAB/'sealed'/(arm+('.json' if mode=='gate' else '.gguf'))
    model = CLEAN if arm=='original' else BASE
    receipt = dict(header,split=split,arm=arm,backend=backend,tasks=digest(tasks),evaluator=sha(__file__),
                   model=ORIGINAL if arm=='original' else MODEL,adapter=sha(adapter) if adapter else None)
    if not (folder/'header.json').exists():
        save(folder/'header.json',receipt)
    insist(receipt==read(folder/'header.json'), 'cannot mix runs')
    rows = []
    with Worker(backend,mode,model,adapter) as runner:
        for i,v in enumerate(tasks):
            path = folder/(v['id']+'.json')
            if not path.exists():
                row,data = sample(runner,v,split=='test')
                if data is not None:
                    with path.with_suffix('.f32').open('xb') as f:
                        f.write(data.tobytes())
                save(path,row)
            row = read(path)
            insist(row['id']==v['id'] and row['grade']==assess(v,row['text'],row['ended']), 'grade')
            if 'logits_sha256' in row:
                insist(sha(path.with_suffix('.f32'))==row['logits_sha256'],'saved logits')
            rows.append(row)
            if (i+1)%16==0:
                print(split,backend,arm,i+1,'/',len(tasks),flush=True)
    summary = totals(tasks,rows)
    print(split,backend,arm,summary,flush=True)
    report = dict(receipt,device=runner.info,rows=rows,summary=summary)
    dest = (HERE/'runs' if split=='test' else LAB/'development')/(backend+'-'+arm+'.json')
    if dest.exists():
        insist(read(dest)==report,'report changed')
    else:
        save(dest,report)
    return dict(sha256=sha(dest),summary=summary)


def run(split,backend):
    insist((split=='dev' and backend=='cpu') or (split=='test' and backend in BACKENDS),'split')
    header = preflight(split=='test')
    if split=='test':
        from .seal import verify_seal
        header['sealed']=verify_seal()
    result = {}
    for arm in (DEV_NAMES if split=='dev' else ARMS):
        result[arm] = evaluate(split,backend,arm,header)
    if split=='dev':
        winners = {k:max((f'{k}-{i}' for i in range(3)),key=lambda a:selection(result[a]['summary']))
                   for k in METHODS}
        save(HERE/'development.json',dict(header,arms=result,chosen=winners))
        print('selected',winners)
    else:
        save(HERE/f'summary-{backend}.json',dict(header,arms=result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['dev','test'])
    p.add_argument('backend',choices=BACKENDS)
    args = p.parse_args()
    run(args.split,args.backend)
