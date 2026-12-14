import numpy as np
from gguf_debugger.reader import GGUF
from research.ternary.study import values
from ..run import HERE as PARENT,WORK as RAW,CLEAN,read,save,worker,sha
from .run import HERE

def fit():
 pilot=read(PARENT/'pilot-cpu.json')['rows'];cases=read(PARENT/'tasks.json')['pilot']
 selected=[(v,r) for v,r in zip(cases,pilot) if v['kind']=='copy']
 with worker('cpu') as w:
  input_ids=[w.tokens(' '+chr(k)) for k in range(65,91)];output_ids=[w.tokens(chr(k)) for k in range(65,91)]
 assert all(len(x)==1 for x in input_ids+output_ids)
 with GGUF(CLEAN) as model:
  tensors=model.tensors(limit=1000)['items'];emb=values(CLEAN,next(t for t in tensors if t['name']=='token_embd.weight'))
  norm=np.array(values(CLEAN,next(t for t in tensors if t['name']=='output_norm.weight')),float)
  inputs=np.array([emb[t[0]] for t in input_ids],float);head=np.array([emb[t[0]] for t in output_ids],float)
 targets=[]
 for v,r in selected:
  with np.load(RAW/'pilot/cpu'/(v['id']+'.npz')) as f:h=f['x'][47].astype(float)
  targets.append(h/np.sqrt(np.mean(h*h)+1e-6)*norm)
 y=np.array(targets);x=inputs[:12];mx=x.mean(0);my=y.mean(0);a=x-mx;g=a@a.T;lam=.01*np.trace(g)/len(x)
 solve=lambda target:np.linalg.solve(g+lam*np.eye(len(g)),target-target.mean(0))
 b=solve(y);rng=np.random.default_rng(217037);shuffled=solve(rng.permutation(y))
 random=rng.normal(size=b.shape);random*=np.linalg.norm(b)/np.linalg.norm(random)
 shared=dict(inputs=inputs.tolist(),head=head.tolist(),input_mean=mx.tolist(),output_mean=my.tolist(),basis=a.tolist())
 save(HERE/'models.json',dict(shared=shared,derived=b.tolist(),shuffled=shuffled.tolist(),random=random.tolist(),input_ids=input_ids,output_ids=output_ids,source=sha(CLEAN),protocol=sha(HERE/'protocol.md'),program=sha(__file__),ridge=float(lam)))
if __name__=='__main__':fit()
