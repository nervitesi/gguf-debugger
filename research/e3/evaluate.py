"""Evaluate frozen models in a separate Python process containing no Qwen files."""
import json,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
from .run import HERE,WORK,read,save,sha,CLEAN
from .design import partition,pilot
from .autonomous import predict
from gguf_debugger.reader import GGUF
from research.ternary.study import values

def evaluate():
 models=read(HERE/'models.json');tasks=partition('test');result={}
 for name,model in models.items():
  with tempfile.TemporaryDirectory() as td:
   folder=Path(td);source=(HERE/'autonomous.py').read_bytes();(folder/'infer.py').write_bytes(source)
   encoded=json.dumps(model).encode();(folder/'model.json').write_bytes(encoded)
   start=time.perf_counter()
   p=subprocess.run([sys.executable,'-I','-B','-S','infer.py','model.json'],cwd=folder,input=''.join(json.dumps([v['a'],v['b']])+'\n' for v in tasks),text=True,capture_output=True,check=True,env={})
   elapsed=time.perf_counter()-start
   outputs=[json.loads(line) for line in p.stdout.splitlines()]
  insist=len(outputs)==len(tasks)
  assert insist
  for v,r in zip(tasks,outputs):assert (r['label'],r['margin'])==predict(model,v['a'],v['b'])
  info=dict(peak_rss_bytes=json.loads(p.stderr)['peak_rss_bytes'],correct=sum(r['label']==v['answer'] for v,r in zip(tasks,outputs)),n=20,outputs=outputs,model_bytes=len(encoded),code_bytes=len(source),seconds_including_python_startup=elapsed,parameters=21)
  for backend in ('cpu','metal'):
   rows=read(HERE/f'test-{backend}.json')['rows']
   truth=np.array([r['margin'] for r in rows]);scores=np.array([r['margin'] for r in outputs])
   error=float(np.linalg.norm(scores-truth)/np.linalg.norm(truth))
   agreement=sum(r['label']==('A' if t['margin']>=0 else 'B') for r,t in zip(outputs,rows))
   info[backend]=dict(agreement=agreement,relative_margin_error=error,passes=info['correct']>=18 and agreement>=18 and error<.2)
  result[name]=info
 result['manual']=dict(correct=sum(('A' if v['a']>=v['b'] else 'B')==v['answer'] for v in tasks),n=20)
 result['constant_A']=dict(correct=sum(v['answer']=='A' for v in tasks),n=20)
 # Independently recompute the native output projection from source weights and captured residuals.
 with GGUF(CLEAN) as model:
  ts=model.tensors(limit=1000)['items'];head=next(t for t in ts if t['name']=='token_embd.weight');norm=next(t for t in ts if t['name']=='output_norm.weight')
  scale=np.array(values(CLEAN,norm),float)
  matrix=values(CLEAN,head)
  errors=[]
  for backend in ('cpu','metal'):
   for split in ('fit','dev','test'):
    for r in read(HERE/f'{split}-{backend}.json')['rows']:
     path=WORK/split/backend/(r['id']+'.npz');assert sha(path)==r['array']
     with np.load(path) as a:h=a['x'][47].astype(float)
     vector=matrix[r['ids'][0]].astype(float)-matrix[r['ids'][1]].astype(float)
     predicted=(h/np.sqrt(np.mean(h*h)+1e-6)*scale)@vector
     errors.append(abs(predicted-r['margin']))
 result['readout_max_error']=max(errors)
 result['source']=sha(CLEAN)
 result['models']=sha(HERE/'models.json')
 save(HERE/'evaluation.json',result)
 print({k:v if not isinstance(v,dict) else {j:z for j,z in v.items() if j!='outputs'} for k,v in result.items()},flush=True)
if __name__=='__main__':evaluate()
