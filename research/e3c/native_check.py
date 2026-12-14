"""Validate masked patch mechanics independently of the discovery outcome."""
import numpy as np
from .routing import worker,HERE,save,read,BIN,sha
from .design import cases
from research.e3b.run import worker as old_worker

def run():
 results=[]
 for b in ('cpu','metal'):
  with worker(b) as w,old_worker(b) as old:
   for v in cases('dev')[:2]:
    a=old.free(v['prompt']);q=w.free(v['prompt'])
    assert a['frames']==q['frames'] and a['text']==q['text'] and a['eog']==q['eog']
    base,data=w.send(prompt=v['prompt'],replay='',capture=-2)
    donor=data.reshape(48,896)[:24]
    result,_=w.send(prompt=v['prompt'],replay='',capture=-2,head_donor=donor.tolist(),head_groups=[[231],[231,256]],seed=217039)
    rows=[]
    for r in result['head_actions']:
     delta=max(abs(r['swap'][k]-r['sham'][k]) for k in ('le','lt','max'))
     # Replacing a head by its own captured value is a non-destructive control.
     rows.append(dict(heads=r['heads'],norm=r['swap_norm'],max_error=delta,same_top=r['swap']['top']==r['sham']['top']))
     assert r['swap_norm']==0 and r['swap']['top']==r['sham']['top'] and delta<.01
    results.append(dict(id=v['id'],backend=b,baseline_identical=True,self_swap=rows))
 save(HERE/'native-checks.json',dict(native=sha(BIN),rows=results))
if __name__=='__main__':run()
