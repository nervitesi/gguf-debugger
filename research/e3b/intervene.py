"""Paired-state swaps with donor outputs observed before the intervention."""
import sys
import numpy as np
from .run import *

def run(phase,backend):
 tasks=partition(phase);rows=read(HERE/f'{phase}-{backend}.json')['rows'];out=[]
 with worker(backend) as w:
  for i,v in enumerate(tasks):
   # Cycle deterministically to a case with a distinct native first output token.
   j=next((i+k)%len(rows) for k in range(1,len(rows)) if rows[(i+k)%len(rows)]['generated'][0]!=rows[i]['generated'][0])
   path=WORK/phase/backend/(v['id']+'-swap.json')
   if not path.exists():
    with np.load(WORK/phase/backend/(tasks[j]['id']+'.npz')) as f:d=f['x']
    ids=[rows[i]['generated'][0],rows[j]['generated'][0]]
    result,_=w.send(prompt=v['prompt'],replay='',capture=-2,readout_ids=ids,donor=d.tolist(),seed=217035+i)
    save(path,result)
   z=read(path);delta=max(abs(z['sham'][key]-z['frames'][0][key]) for key in ('le','lt','max'))
   out.append(dict(id=v['id'],donor=tasks[j]['id'],target_token=rows[j]['generated'][0],receipt=sha(path),sham_error=delta,result=z))
   print(phase,backend,i,delta,flush=True)
 doc=dict(native=sha(BIN),observations=sha(HERE/f'{phase}-{backend}.json'),program=sha(__file__),rows=out)
 dest=HERE/f'swaps-{phase}-{backend}.json'
 if not dest.exists():save(dest,doc)
 insist(read(dest)==doc,'changed report')
if __name__=='__main__':run(*sys.argv[1:])
