"""Reopen all first-step logit and activation payloads on both backends."""
import numpy as np
from .run import *
def run():
 results=[]
 for split in ('pilot','fit','dev','test'):
  docs=[read(HERE/f'{split}-{b}.json')['rows'] for b in ('cpu','metal')]
  for a,b in zip(*docs):
   arrays=[]
   for backend,r in zip(('cpu','metal'),(a,b)):
    path=WORK/split/backend/(r['id']+'.npz');insist(sha(path)==r['array'],'raw hash')
    with np.load(path) as f:x=f['x'];z=f['z']
    insist(x.shape==(48,896) and z.shape==(151936,) and np.isfinite(x).all() and np.isfinite(z).all(),'raw shape/values')
    insist(int(z.argmax())==r['frame']['top']==r['generated'][0],'raw argmax')
    insist(float(z[r['ids'][0]]-z[r['ids'][1]])==r['margin'],'raw margin')
    arrays.append(z)
   results.append(dict(split=split,id=a['id'],max_error=float(np.abs(arrays[0]-arrays[1]).max()),same_top=int(arrays[0].argmax())==int(arrays[1].argmax())))
 save(HERE/'raw-audit.json',dict(rows=results,logit_pairs=len(results)*151936,first_positions=len(results)))
if __name__=='__main__':run()
