"""Original-model observations and native causal swaps, no training."""
import sys
import numpy as np
from pathlib import Path
from research.e2.lab import Worker,CLEAN,ROOT,save,read
from research.e2.design import ORIGINAL,sha,insist,digest
from .design import pilot,cases

def partition(split):return cases(read(HERE/'chosen.json')['kind'],split)
HERE=Path(__file__).resolve().parent
WORK=ROOT/'traces/e3b'
BIN=ROOT/'build/bin/gguf-e3'
def worker(backend):
    w=Worker(backend,'inspect',CLEAN);w.cmd[0]=BIN;return w

def run(phase,backend):
    tasks=pilot() if phase=='pilot' else partition(phase)
    folder=WORK/phase/backend;folder.mkdir(parents=True,exist_ok=True)
    header=dict(model=sha(CLEAN),native=sha(BIN),program=sha(__file__),design=sha(HERE/'design.py'),protocol=sha(HERE/'protocol.md'),tasks=digest(tasks),backend=backend,phase=phase)
    insist(header['model']==ORIGINAL,'source identity')
    if not (folder/'header.json').exists():save(folder/'header.json',header)
    insist(read(folder/'header.json')==header,'cache header')
    rows=[]
    with worker(backend) as w:
        ids=[w.tokens(k)[0] for k in ('A','B')]
        insist(all(len(w.tokens(k))==1 for k in ('A','B')),'label tokenization')
        for v in tasks:
            path=folder/(v['id']+'.json')
            if not path.exists():
                free=w.free(v['prompt'])
                fixed,z=w.send(prompt=v['prompt'],replay='',logits=True,readout_ids=ids)
                atlas,x=w.send(prompt=v['prompt'],replay='',capture=-2,readout_ids=ids)
                insist(fixed['frames']==atlas['frames'] and fixed['frames'][0]['top']==free['frames'][0]['top'],'capture identity')
                with path.with_suffix('.npz').open('xb') as f:np.savez(f,x=x.reshape(48,896),z=z)
                text=free['text'].strip()
                r=dict(id=v['id'],text=free['text'],generated=[f['top'] for f in free['frames']],ended=free['eog'],correct=text==v['answer'] and free['eog'],frame=fixed['frames'][0],ids=ids,margin=float(z[ids[0]]-z[ids[1]]),array=sha(path.with_suffix('.npz')))
                save(path,r)
            row=read(path);insist(row['array']==sha(path.with_suffix('.npz')),'cache array');rows.append(row)
        doc=dict(header=header,device=w.info,rows=rows)
    dest=HERE/f'{phase}-{backend}.json'
    if not dest.exists():save(dest,doc)
    insist(read(dest)==doc,'changed report')
    print(phase,backend,sum(r['correct'] for r in rows),len(rows),flush=True)

def swaps(phase,backend):
    tasks=partition(phase);rows=read(HERE/f'{phase}-{backend}.json')['rows']
    output=[]
    with worker(backend) as w:
        for i,v in enumerate(tasks):
            path=WORK/phase/backend/(v['id']+'-swap.json')
            # Donor is the reversed pair captured without needing its label.
            from .design import task
            donor=task(v['b'],v['a'],0,phase)
            if not path.exists():
                _,d=w.send(prompt=donor['prompt'],replay='',capture=-2,readout_ids=rows[i]['ids'])
                result,_=w.send(prompt=v['prompt'],replay='',capture=-2,readout_ids=rows[i]['ids'],donor=d.reshape(48,896).tolist(),seed=217034+i)
                insist(result['sham']==result['frames'][-1],'sham changed')
                save(path,result)
            output.append(dict(id=v['id'],receipt=sha(path),result=read(path)))
            print('swap',phase,backend,i,flush=True)
    dest=HERE/f'swaps-{phase}-{backend}.json'
    if not dest.exists():save(dest,dict(native=sha(BIN),observations=sha(HERE/f'{phase}-{backend}.json'),rows=output))
if __name__=='__main__':
    phase,backend=sys.argv[1:]
    swaps(phase[6:],backend) if phase.startswith('swaps-') else run(phase,backend)
