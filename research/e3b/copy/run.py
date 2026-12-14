import sys
import numpy as np
from ..run import worker,ROOT,sha,CLEAN,save,read,BIN
from ..design import row
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=ROOT/'traces/e3b-copy'
def tasks(split):
 return [row('copy',chr(k),0,k,split) for k in (range(77,84) if split=='dev' else range(84,91))]
def run(split,backend):
 folder=WORK/split/backend;folder.mkdir(parents=True,exist_ok=True);rows=[]
 with worker(backend) as w:
  for v in tasks(split):
   path=folder/(v['id']+'.json')
   if not path.exists():
    r=w.free(v['prompt']);q,x=w.send(prompt=v['prompt'],replay='',capture=-2)
    insist=q['frames'][0]['top']==r['frames'][0]['top'];assert insist
    with path.with_suffix('.npz').open('xb') as f:np.savez(f,x=x.reshape(48,896))
    save(path,dict(task=v,text=r['text'],ended=r['eog'],generated=[v['top'] for v in r['frames']],correct=r['eog'] and r['text'].strip()==v['answer'],array=sha(path.with_suffix('.npz'))))
   r=read(path);assert r['array']==sha(path.with_suffix('.npz'));rows.append(r)
 dest=HERE/f'{split}-{backend}.json'
 if not dest.exists():save(dest,dict(source=sha(CLEAN),native=sha(BIN),protocol=sha(HERE/'protocol.md'),program=sha(__file__),rows=rows))
 print(split,backend,sum(r['correct'] for r in rows),len(rows),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
