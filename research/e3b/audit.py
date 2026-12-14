"""Portable audit of capability tests, algebraic fitting, and autonomous results."""
import json,math
from pathlib import Path
from research.e2.design import sha,insist,ORIGINAL
from .design import pilot,cases
from .autonomous import predict,features
from .copy.autonomous import predict as copy_predict
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_bytes())
def evidence():
 result={}
 for backend in ('cpu','metal'):
  rows=read(HERE/f'pilot-{backend}.json')['rows']
  for v,r in zip(pilot(),rows,strict=True):insist(r['correct']==(r['ended'] and r['text'].strip()==v['answer']),'pilot score')
  summary={k:sum(r['correct'] for v,r in zip(pilot(),rows) if v['kind']==k) for k in ('add','negate','copy','last')}
  for split in ('fit','dev','test'):
   data=read(HERE/f'{split}-{backend}.json');h=data['header']
   insist(h['model']==ORIGINAL and h['program']==sha(HERE/'run.py') and h['protocol']==sha(HERE/'protocol.md') and h['design']==sha(HERE/'design.py'),'source binding')
   for v,r in zip(cases('add',split),data['rows'],strict=True):insist(r['correct']==(r['ended'] and r['text'].strip()==v['answer']),'addition score')
   summary[split]=sum(r['correct'] for r in data['rows'])
  result[backend]=summary
 models=read(HERE/'models.json');evaluation=read(HERE/'evaluation.json')
 fit=cases('add','fit');observed=read(HERE/'fit-cpu.json')['rows'];gradient=[0.]*6
 for v,r in zip(fit,observed):
  _,score=predict(models['derived'],v['a'],v['b']);target=int(r['text'].strip());x=features(v['a'],v['b'])
  gradient=[g+(score-target)*z for g,z in zip(gradient,x)]
 insist(max(map(abs,gradient))<1e-7,'normal equations')
 result['normal_residual']=max(map(abs,gradient))
 tasks=cases('add','test');result['autonomous_addition']={}
 for name,model in models.items():
  stats={}
  for backend in ('cpu','metal'):
   info=evaluation[name][backend];rows=info['rows'];insist(len(rows)==len(tasks),'autonomous coverage')
   for v,r in zip(tasks,rows):
    value,score=predict(model,v['a'],v['b'])
    if backend=='cpu':insist(value==r['value'] and score==r['raw'],'CPU formula')
   count=sum(str(r['value'])==v['answer'] for v,r in zip(tasks,rows));insist(count==info['correct'],'autonomous score');stats[backend]=count
  result['autonomous_addition'][name]=stats
 site=read(HERE/'selection.json')['site'];result['addition_swaps']={}
 for backend in ('cpu','metal'):
  rows=read(HERE/f'swaps-test-{backend}.json')['rows']
  result['addition_swaps'][backend]=dict(site=site,target=sum(r['result']['swap'][site]['swap']['top']==r['target_token'] for r in rows),random=sum(r['result']['swap'][site]['noise']['top']==r['target_token'] for r in rows),n=len(rows),sham_max=max(r['sham_error'] for r in rows))
 c=HERE/'copy';book=read(c/'models.json');result['copy']={}
 for b in ('cpu','metal'):
  result['copy'][b]={}
  for s in ('dev','test'):
   rows=read(c/f'{s}-{b}.json')['rows']
   for r in rows:insist(r['correct']==(r['ended'] and r['text'].strip()==r['task']['answer']),'teacher copy')
   result['copy'][b][s]=sum(r['correct'] for r in rows)
  swaps=read(c/f'swaps-{b}.json')['rows']
  result['copy'][b]['swap_target']=sum(r['result']['swap'][47]['swap']['top']==r['target'] for r in swaps)
  result['copy'][b]['random_target']=sum(r['result']['swap'][47]['noise']['top']==r['target'] for r in swaps)
  result['copy'][b]['sham_max']=max(max(abs(r['result']['sham'][key]-r['result']['frames'][0][key]) for key in ('le','lt','max')) for r in swaps)
 copy_eval=read(c/'evaluation.json');result['autonomous_copy']={}
 for name in ('derived','shuffled','random'):
  model=dict(shared=book['shared'],weights=book[name]);counts={}
  for split in ('dev','test'):
   for b in ('cpu','metal'):
    info=copy_eval[name][split+'-'+b];rows=info['rows'];letters=[chr(k) for k in (range(77,84) if split=='dev' else range(84,91))]
    if b=='cpu':
     for letter,r in zip(letters,rows,strict=True):insist(copy_predict(model,letter)[0]==r['letter'],'copy matrix reconstruction')
    count=sum(letter==r['letter'] for letter,r in zip(letters,rows));insist(count==info['correct'],'copy candidate score');counts[split+'-'+b]=count
  result['autonomous_copy'][name]=counts
 result['same_teacher_sequences']=sum(a['generated']==b['generated'] for split in ('pilot','fit','dev','test') for a,b in zip(read(HERE/f'{split}-cpu.json')['rows'],read(HERE/f'{split}-metal.json')['rows']))
 return result
if __name__=='__main__':
 for name,value in read(HERE/'manifest.json').items():insist(sha(HERE/name)==value,'changed '+name)
 insist(evidence()==read(HERE/'audit.json'),'audit differs')
 print('Capability scores, normal equations, autonomous predictions and causal comparisons verified')
