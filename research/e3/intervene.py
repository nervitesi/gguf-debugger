"""Persist native interventions before evaluating neutral-control drift."""
import sys
import numpy as np
from .run import *
from .design import task

def run(phase,backend):
 tasks=partition(phase);rows=read(HERE/f'{phase}-{backend}.json')['rows'];out=[]
 with worker(backend) as w:
  for i,v in enumerate(tasks):
   path=WORK/phase/backend/(v['id']+'-swap.json')
   if not path.exists():
    donor=task(v['b'],v['a'],0,phase)
    _,d=w.send(prompt=donor['prompt'],replay='',capture=-2,readout_ids=rows[i]['ids'])
    result,_=w.send(prompt=v['prompt'],replay='',capture=-2,readout_ids=rows[i]['ids'],donor=d.reshape(48,896).tolist(),seed=217034+i)
    save(path,result)
   result=read(path)
   delta=max(abs(result['sham'][key]-result['frames'][-1][key]) for key in ('le','lt','max'))
   out.append(dict(id=v['id'],receipt=sha(path),sham_error=delta,sham_same_top=result['sham']['top']==result['frames'][-1]['top'],result=result))
   print(phase,backend,i,delta,flush=True)
 dest=HERE/f'swaps-{phase}-{backend}.json'
 doc=dict(native=sha(BIN),observations=sha(HERE/f'{phase}-{backend}.json'),program=sha(__file__),rows=out)
 if not dest.exists():save(dest,doc)
 insist(read(dest)==doc,'changed interventions')
if __name__=='__main__':run(*sys.argv[1:])
