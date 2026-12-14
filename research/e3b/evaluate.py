"""CPU and Metal execution without Qwen, plus native intervention predictions."""
import json,sys,subprocess,tempfile,time,shutil
import numpy as np
from .run import *
from .autonomous import predict,features

def evaluate():
 models=read(HERE/'models.json');tasks=partition('test');selection=read(HERE/'selection.json');site=selection['site']
 result={}
 for name,model in models.items():
  result[name]={}
  for backend in ('cpu','metal'):
   with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp);(folder/'model.json').write_text(json.dumps(model))
    if backend=='cpu':
     shutil.copyfile(HERE/'autonomous.py',folder/'infer.py');command=[sys.executable,'-I','-B','-S','infer.py','model.json']
    else:
     shutil.copyfile(ROOT/'build/bin/e3b-metal',folder/'infer');(folder/'infer').chmod(0o700);command=['./infer','model.json']
    start=time.perf_counter()
    p=subprocess.run(command,cwd=folder,env={},input=''.join(json.dumps([v['a'],v['b']])+'\n' for v in tasks),text=True,capture_output=True,check=True)
    elapsed=time.perf_counter()-start
    rows=[json.loads(line) for line in p.stdout.splitlines()];insist(len(rows)==len(tasks),'isolation output')
   info=dict(rows=rows,correct=sum(str(r['value'])==v['answer'] for v,r in zip(tasks,rows)),n=len(tasks),seconds_including_startup=elapsed)
   teacher=read(HERE/f'test-{backend}.json')['rows']
   info['teacher_agreement']=sum(str(r['value'])==q['text'].strip() for r,q in zip(rows,teacher))
   info['teacher_correct']=sum(r['correct'] for r in teacher)
   result[name][backend]=info
 result['manual_correct']=len(tasks)
 result['model_bytes']={name:len(json.dumps(model).encode()) for name,model in models.items()}
 # How much of the result can the measured internal coordinate read?
 probes=read(HERE/'probes.json');latent=[]
 for b in ('cpu','metal'):
  rows=read(HERE/f'test-{b}.json')['rows'];swaps=read(HERE/f'swaps-test-{b}.json')['rows'];lookup={v['id']:v for v in tasks};count=0;random=0;predicted=0;headonly=0;sham=0;matches=0;errors=[];abstract=0
  for v,r,s in zip(tasks,rows,swaps):
   with np.load(WORK/'test'/b/(v['id']+'.npz')) as f:
    h=f['x'][site].astype(float);z=f['z']
   coordinate=float(h@np.array(probes[site]['weights'])+probes[site]['intercept']);errors.append(abs(coordinate-int(r['text'].strip())))
   count+=s['result']['swap'][site]['swap']['top']==s['target_token']
   random+=s['result']['swap'][site]['noise']['top']==s['target_token']
   headonly+=s['result']['swap'][47]['swap']['top']==s['target_token']
   donor=lookup[s['donor']];value,_=predict(models['derived'],donor['a'],donor['b'])
   # Compare the first token only. The remaining generation is not patched here.
   target=next(q['generated'][0] for vv,q in zip(tasks,rows) if vv['id']==s['donor'])
   donor_text=next(q['text'].strip() for vv,q in zip(tasks,rows) if vv['id']==s['donor'])
   with np.load(WORK/'test'/b/(s['donor']+'.npz')) as donor_file:donor_h=donor_file['x'][site].astype(float)
   abstract_value=round(float(donor_h@np.array(probes[site]['weights'])+probes[site]['intercept']))
   abstract+=str(abstract_value)==donor_text and s['result']['swap'][site]['swap']['top']==target
   predicted+=str(value)==donor_text and s['result']['swap'][site]['swap']['top']==target
   sham=max(sham,s['sham_error']);matches+=s['result']['sham']['top']==s['result']['frames'][0]['top']
  latent.append(dict(backend=b,site=site,swap_target=count,random_target=random,last_residual_target=headonly,autonomous_predicted_swap=predicted,abstract_state_predicted_swap=abstract,n=len(tasks),coordinate_mean_absolute_error=float(np.mean(errors)),sham_max=sham,sham_same_winner=matches))
 result['interventions']=latent
 result['source']=sha(CLEAN);result['models']=sha(HERE/'models.json');result['selection']=sha(HERE/'selection.json')
 save(HERE/'evaluation.json',result)
 print({k:v if not isinstance(v,dict) else {b:{z:y for z,y in t.items() if z!='rows'} for b,t in v.items()} for k,v in result.items() if k not in ('model_bytes',)},flush=True)
if __name__=='__main__':evaluate()
