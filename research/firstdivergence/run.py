"""Locate reference divergence without treating equivalent Python as incorrect."""
import argparse
from pathlib import Path
import numpy as np
from research.e2.design import ORIGINAL,END,sha,insist,digest
from research.e2.lab import ROOT,CLEAN,BIN,Worker,save,read
from research.e2.score import assess
from research.ternary3.sensitivity import causal,BINARY
from .design import cases
HERE=Path(__file__).resolve().parent
WORK=ROOT/'traces/firstdivergence'

def first(generated,reference):
    return next((i for i,(a,b) in enumerate(zip(generated,reference)) if a!=b),None)

def run(backend):
    tasks=cases('test');WORK.mkdir(parents=True,exist_ok=True)
    header=dict(model=sha(CLEAN),native=sha(BIN),capture=sha(BINARY),protocol=sha(HERE/'protocol.md'),program=sha(__file__),design=sha(HERE/'design.py'),tasks=digest(tasks),backend=backend)
    insist(header['model']==ORIGINAL,'source identity')
    folder=WORK/backend;folder.mkdir(exist_ok=True)
    h=folder/'header.json'
    if not h.exists():save(h,header)
    insist(read(h)==header,'different cached run')
    rows=[]
    with Worker(backend,model=CLEAN) as worker,causal(backend) as observer:
        for v in tasks:
            path=folder/(v['id']+'.json')
            if not path.exists():
                free=worker.free(v['prompt'])
                fixed,z=worker.send(prompt=v['prompt'],replay=v['ref'],logits=True)
                z=z.reshape(-1,151936)
                generated=[f['top'] for f in free['frames']];ref=fixed['replay']+[END]
                idx=first(generated,ref)
                insist(idx is not None or generated==ref,'incomplete matching prefix')
                count=min(len(generated),len(ref)) if idx is None else idx+1
                insist(generated[:count]==[f['top'] for f in fixed['frames'][:count]],'common history differs')
                captured,y=observer.send(prompt=v['prompt'],replay=v['ref'],capture=38)
                insist([f['top'] for f in captured['frames']]==[f['top'] for f in fixed['frames']],'capture changes replay')
                y=y.reshape(-1,896)
                grade=assess(v,free['text'],free['eog'])
                category='alternative_correct' if grade['ok'] and idx is not None else ('reference_match' if idx is None else 'failed_answer_reference_difference')
                with path.with_suffix('.f32').open('xb') as f:f.write(z.tobytes())
                row=dict(id=v['id'],family=v['family'],pair=v.get('pair'),text=free['text'],generated=generated,ended=free['eog'],grade=grade,reference=ref,
                    forced=[f['top'] for f in fixed['frames']],first=idx,category=category,
                    logits=sha(path.with_suffix('.f32')),positions=len(z),prompt_tokens=len(free['input_ids']))
                if idx is not None:
                    row.update(expected=ref[idx],actual=generated[idx],margin=float(z[idx,ref[idx]]-z[idx,generated[idx]]),residual=y[idx].tolist())
                save(path,row)
            row=read(path)
            insist(row['id']==v['id'] and row['grade']==assess(v,row['text'],row['ended']) and sha(path.with_suffix('.f32'))==row['logits'],'cache integrity')
            rows.append(row);print(backend,v['id'],row['grade'],row['first'],flush=True)
    result=dict(header,rows=rows)
    dest=HERE/(backend+'.json')
    if not dest.exists():save(dest,result)
    insist(read(dest)==result,'previous report differs')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('backend',choices=['cpu','metal']);run(p.parse_args().backend)
