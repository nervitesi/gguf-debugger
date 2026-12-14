"""Direct coefficient and latent-coordinate calculation from Qwen responses."""
import numpy as np
from .run import *
from .autonomous import features

def fit():
 tasks=partition('fit');obs=read(HERE/'fit-cpu.json')['rows']
 y=np.array([int(r['text'].strip()) for r in obs],float)
 x=np.array([features(v['a'],v['b']) for v in tasks],float)
 coefficients=np.linalg.pinv(x,rcond=1e-10)@y
 models=dict(derived=dict(coefficients=coefficients.tolist()))
 rng=np.random.default_rng(217035)
 models['shuffled']=dict(coefficients=(np.linalg.pinv(x,rcond=1e-10)@rng.permutation(y)).tolist())
 z=rng.normal(size=6);z*=np.linalg.norm(coefficients)/np.linalg.norm(z)
 models['random']=dict(coefficients=z.tolist())
 # Fit all 48 latent coordinates before selecting a causal site on development.
 arrays=[]
 for v in tasks:
  with np.load(WORK/'fit/cpu'/(v['id']+'.npz')) as f:arrays.append(f['x'])
 h=np.array(arrays,float);probes=[]
 for site in range(48):
  a=h[:,site];mean=a.mean(0);c=a-mean
  w=c.T@np.linalg.solve(c@c.T+.01*np.eye(len(c)),y-y.mean())
  probes.append(dict(weights=w.tolist(),intercept=float(y.mean()-mean@w)))
 save(HERE/'probes.json',probes)
 swaps=read(HERE/'swaps-dev-cpu.json')['rows'];scores=[]
 for site in range(48):
  count=sum(r['result']['swap'][site]['swap']['top']==r['target_token'] for r in swaps)
  noise=sum(r['result']['swap'][site]['noise']['top']==r['target_token'] for r in swaps)
  scores.append(dict(swap=count,random=noise,effect=count-noise))
 # Earliest site among maximizers, with accuracy as a secondary criterion.
 site=max(range(48),key=lambda s:(scores[s]['effect'],scores[s]['swap'],-s))
 save(HERE/'selection.json',dict(site=site,scores=scores))
 save(HERE/'models.json',models)
 save(HERE/'fit-receipt.json',dict(observations=sha(HERE/'fit-cpu.json'),program=sha(__file__),models=sha(HERE/'models.json'),probes=sha(HERE/'probes.json'),residual=float(np.max(np.abs(x@coefficients-y)))))
 print(coefficients,site,scores[site],flush=True)
if __name__=='__main__':fit()
