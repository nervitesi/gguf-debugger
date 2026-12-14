"""Direct ridge calculation from native fit margins. No gold labels in fitting."""
import numpy as np
from .run import HERE,WORK,read,save
from .design import partition

def features(tasks):
 x=np.zeros((len(tasks),20))
 for i,v in enumerate(tasks):x[i,v['a']]=1;x[i,10+v['b']]=1
 return x

def solve(x,y):
 mean=x.mean(0);z=x-mean
 w=np.linalg.solve(z.T@z+.01*np.eye(20),z.T@(y-y.mean()))
 return dict(weights=w.tolist(),intercept=float(y.mean()-mean@w))

def fit():
 tasks=partition('fit');x=features(tasks)
 y=np.array([r['margin'] for r in read(HERE/'fit-cpu.json')['rows']])
 normal=solve(x,y)
 rng=np.random.default_rng(217034)
 shuffled=solve(x,rng.permutation(y))
 w=rng.normal(size=20);w*=np.linalg.norm(normal['weights'])/np.linalg.norm(w)
 models=dict(derived=normal,shuffled=shuffled,random=dict(weights=w.tolist(),intercept=normal['intercept']))
 save(HERE/'models.json',models)
 # Pick one site based only on native development swaps, using all cases including errors.
 rows=read(HERE/'swaps-dev-cpu.json')['rows']
 scores=[]
 for site in range(48):
  vals=[]
  for v,r in zip(partition('dev'),rows):
   d=r['result'];s=d['swap'][site]
   margin=lambda q:q['le']-q['lt']
   direction=1 if v['a']>v['b'] else -1
   vals.append(direction*(margin(s['noise'])-margin(s['swap'])))
  scores.append(float(np.mean(vals)))
 chosen=int(np.argmax(scores))
 save(HERE/'selection.json',dict(site=chosen,effects=scores,method='development only; positive swap effect after matched random control'))
 print(chosen,scores[chosen],flush=True)
if __name__=='__main__':fit()
