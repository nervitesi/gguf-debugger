"""Frozen attention ranking and native head-level causal interventions."""
import sys
import numpy as np
from .attention import HERE,WORK,read,save,sha,ROOT
from .design import cases
from research.e2.lab import Worker,CLEAN
from research.e2.design import insist
BIN=ROOT/'build/bin/gguf-e3c'

def worker(b):
 w=Worker(b,'inspect',CLEAN);w.cmd[0]=BIN;return w

def rank():
 rows=read(HERE/'attention-fit-cpu.json')['rows']
 mass=np.mean([r['mass'] for r in rows],axis=0).reshape(-1)
 top=np.argsort(-mass,kind='stable')[:8].tolist()
 groups=[[h] for h in top]+[top[:n] for n in (2,4,8)]
 save(HERE/'ranking.json',dict(top=top,mass=mass.tolist(),groups=groups,source=sha(HERE/'attention-fit-cpu.json')))
 print(top,flush=True)

def run(split,b):
 ranking=read(HERE/'ranking.json');groups=ranking['groups'] if split=='dev' else [read(HERE/'selection.json')['heads']]
 items=cases(split);folder=WORK/'routing'/split/b;folder.mkdir(parents=True,exist_ok=True)
 signature=dict(protocol=sha(HERE/'protocol.md'),program=sha(__file__),native=sha(BIN),ranking=sha(HERE/'ranking.json'),groups=groups)
 header=folder/'header.json'
 if not header.exists():save(header,signature)
 insist(signature==read(header),'cache header')
 arrays=[];rows=[]
 with worker(b) as w:
  for v in items:
   p=folder/(v['id']+'.json')
   if not p.exists():
    free=w.free(v['prompt']);q,x=w.send(prompt=v['prompt'],replay='',capture=-2)
    insist(free['frames'][0]['top']==q['frames'][0]['top'],'capture winner')
    with p.with_suffix('.npz').open('xb') as f:np.savez(f,x=x.reshape(48,896))
    save(p,dict(id=v['id'],text=free['text'],ended=free['eog'],generated=[f['top'] for f in free['frames']],correct=free['text'].strip()==v['answer'] and free['eog'],array=sha(p.with_suffix('.npz'))))
   r=read(p);insist(r['array']==sha(p.with_suffix('.npz')),'array hash')
   with np.load(p.with_suffix('.npz')) as f:arrays.append(f['x'])
   rows.append(r)
  actions=[]
  for i,v in enumerate(items):
   j=(i+1)%len(items);p=folder/(v['id']+'-heads.json')
   if not p.exists():
    r,_=w.send(prompt=v['prompt'],replay='',capture=-2,head_groups=groups,head_donor=arrays[j][:24].tolist(),readout_ids=[rows[i]['generated'][0],rows[j]['generated'][0]],seed=217039+i)
    save(p,r)
   actions.append(dict(id=v['id'],donor=items[j]['id'],target=rows[j]['generated'][0],original=rows[i]['generated'][0],result=read(p),receipt=sha(p)))
   print(split,b,i,flush=True)
 doc=dict(signature=signature,device=w.info,rows=rows,actions=actions)
 dest=HERE/f'routing-{split}-{b}.json'
 if not dest.exists():save(dest,doc)
 insist(read(dest)==doc,'changed report')

def select():
 groups=read(HERE/'ranking.json')['groups'];rows=read(HERE/'routing-dev-cpu.json')['actions'];stats=[]
 for i,heads in enumerate(groups):
  swap=sum(r['result']['head_actions'][i]['swap']['top']==r['target'] for r in rows)
  noise=sum(r['result']['head_actions'][i]['noise']['top']==r['target'] for r in rows)
  stats.append(dict(heads=heads,swap=swap,noise=noise,effect=swap-noise))
 best=max(range(len(groups)),key=lambda i:(stats[i]['effect'],stats[i]['swap'],-len(groups[i]),-i))
 save(HERE/'selection.json',dict(index=best,heads=groups[best],development=stats))
 print(best,stats[best],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='rank':rank()
 elif sys.argv[1]=='select':select()
 else:run(*sys.argv[1:])
