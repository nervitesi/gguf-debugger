import sys
import numpy as np
from .run import *
def run(backend):
 items=tasks('test');rows=read(HERE/f'test-{backend}.json')['rows'];result=[]
 folder=WORK/'test'/backend
 with worker(backend) as w:
  for i,v in enumerate(items):
   j=(i+1)%len(items);p=folder/(v['id']+'-swap.json')
   if not p.exists():
    with np.load(folder/(items[j]['id']+'.npz')) as f:donor=f['x']
    z,_=w.send(prompt=v['prompt'],replay='',capture=-2,donor=donor.tolist(),readout_ids=[rows[i]['generated'][0],rows[j]['generated'][0]],seed=217038+i)
    save(p,z)
   z=read(p);result.append(dict(id=v['id'],donor=items[j]['id'],target=rows[j]['generated'][0],receipt=sha(p),result=z))
 dest=HERE/f'swaps-{backend}.json'
 if not dest.exists():save(dest,dict(native=sha(BIN),rows=result))
if __name__=='__main__':run(sys.argv[1])
