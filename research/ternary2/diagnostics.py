"""Projection errors on development states, and full deterministic reconstruction."""
import tempfile
import numpy as np
from gguf_debugger.reader import GGUF
from research.e2.lab import Worker,CLEAN,save,read
from research.ternary.study import TARGET,values
from .study import HERE,WORK,ARMS,capture,signature,cases,sha,insist
from .recover import recover

def run():
    xs=[]
    with Worker('cpu','inspect',CLEAN) as w:
        for v in cases('development'):
            path=WORK/(v['id']+'-projection.npz');receipt=path.with_suffix('.json')
            if not receipt.exists():
                r,x=capture(w,v)
                with path.open('xb') as f:np.savez(f,x=x)
                save(receipt,dict(signature=signature(),array=sha(path),response=r))
            insist(read(receipt)['signature']==signature() and read(receipt)['array']==sha(path),'development capture')
            with np.load(path) as a:xs.append(a['x'])
    x=np.concatenate(xs).astype(float)
    with GGUF(CLEAN) as m:t=next(t for t in m.tensors(limit=1000)['items'] if t['name']==TARGET)
    w=np.array(values(CLEAN,t),dtype=float)
    results={}
    for arm in ARMS[1:]:
        z=np.array(values(WORK/(arm+'.gguf'),t),dtype=float)
        results[arm]=float(np.linalg.norm(x@(z-w).T)/np.linalg.norm(x@w.T))
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        recover(CLEAN,tmp)
    save(HERE/'diagnostics.json',dict(states=len(x),development_error=results,reconstruction_verified=True))
    print(results,flush=True)
if __name__=='__main__':run()
