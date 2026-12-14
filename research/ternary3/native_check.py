"""Compare full baseline logits and independently identify the perturbed residual."""
import numpy as np
from gguf_debugger.reader import GGUF
from research.e2.lab import Worker,CLEAN,save
from research.e2.design import sha
from research.ternary.study import TARGET,values
from .sensitivity import causal,HERE
from .design import cases

def run():
    with GGUF(CLEAN) as model:
        t=next(t for t in model.tensors(limit=1000)['items'] if t['name']==TARGET)
        weight=np.array(values(CLEAN,t),dtype=float)
    results=[]
    for backend in ('cpu','metal'):
        with Worker(backend,'inspect',CLEAN) as original,causal(backend) as new:
            for v in cases('calibration')[:2]:
                for name,prefix in [('operator',v['left']),('eos',v['ref'])]:
                    a,z=original.send(prompt=v['prompt'],replay=prefix,logits=True)
                    b,q=new.send(prompt=v['prompt'],replay=prefix,logits=True)
                    difference=float(np.abs(z-q).max())
                    _,old=original.send(prompt=v['prompt'],replay=prefix,capture=-2)
                    old=old.reshape(2,48,896)[-1]
                    _,y=new.send(prompt=v['prompt'],replay=prefix,capture=38)
                    expected=old[37].astype(float)+weight@old[14].astype(float)
                    residual=float(np.max(np.abs(y.reshape(-1,896)[-1]-expected)))
                    results.append(dict(id=v['id'],backend=backend,kind=name,baseline_max_error=difference,
                        baseline_positions=len(a['frames']),residual_identity_max_error=residual,
                        ok=difference==0 and residual<.001))
                    print(results[-1],flush=True)
    save(HERE/'native-checks.json',dict(results=results,ok=all(r['ok'] for r in results)))
if __name__=='__main__':run()
