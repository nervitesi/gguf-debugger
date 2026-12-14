"""Portable E3 evidence audit. No model or NumPy required."""
import json,math
from pathlib import Path
from research.e2.design import ORIGINAL,sha,insist
from .autonomous import predict
from .design import partition,pilot
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_bytes())
def evidence():
 result={}
 for backend in ('cpu','metal'):
  report=read(HERE/f'pilot-{backend}.json');tasks=pilot()
  insist(report['header']['model']==ORIGINAL,'source')
  for phase in ('pilot','fit','dev','test'):
   h=read(HERE/f'{phase}-{backend}.json')['header']
   insist(h['model']==ORIGINAL and h['backend']==backend and h['program']==sha(HERE/'run.py') and h['design']==sha(HERE/'design.py') and h['protocol']==sha(HERE/'protocol.md'),'frozen observations')
  for v,r in zip(tasks,report['rows'],strict=True):
   insist(r['correct']==(r['text'].strip()==v['answer'] and r['ended']),'pilot score')
  numeric=read(HERE/f'numeric-{backend}.json')['rows']
  for split in ('fit','dev','test'):
   for v,r in zip(partition(split),read(HERE/f'{split}-{backend}.json')['rows'],strict=True):
    insist(r['id']==v['id'] and r['correct']==(r['text'].strip()==v['answer'] and r['ended']),'observed score')
  data=dict(pilot_correct=sum(r['correct'] for r in report['rows']),pilot_n=len(tasks),
    numeric_correct=sum(r['ended'] and r['text'].strip()==str(max(r['task']['a'],r['task']['b'])) for r in numeric),numeric_n=len(numeric))
  for split in ('dev','test'):
   rows=read(HERE/f'swaps-{split}-{backend}.json')['rows'];site=read(HERE/'selection.json')['site']
   effects=[];flips=0
   for v,r in zip(partition(split),rows,strict=True):
    z=r['result'];s=z['swap'][site];gap=lambda x:x['le']-x['lt']
    effects.append((1 if v['a']>v['b'] else -1)*(gap(s['noise'])-gap(s['swap'])))
    flips+=s['swap']['top']!=z['frames'][0]['top']
   data[split]=dict(selected_site=site,effect=sum(effects)/len(effects),winner_changes=flips,
     sham_max=max(r['sham_error'] for r in rows),sham_same_top=all(r['sham_same_top'] for r in rows),n=len(rows))
  result[backend]=data
 # Independent normal-equation residual, including the unpenalized intercept.
 model=read(HERE/'models.json')['derived'];weights=model['weights'];intercept=model['intercept']
 tasks=partition('fit');obs=read(HERE/'fit-cpu.json')['rows'];gradient=[.01*w for w in weights];zero=0
 for v,r in zip(tasks,obs):
  _,score=predict(model,v['a'],v['b']);error=score-r['margin'];zero+=error
  gradient[v['a']]+=error;gradient[10+v['b']]+=error
 residual=max(abs(x) for x in gradient+[zero]);insist(residual<1e-8,'ridge equations')
 evaluation=read(HERE/'evaluation.json')
 for name,model in read(HERE/'models.json').items():
  rows=evaluation[name]['outputs'];tasks=partition('test')
  for v,r in zip(tasks,rows,strict=True):insist(predict(model,v['a'],v['b'])==(r['label'],r['margin']),'standalone prediction')
  insist(sum(v['answer']==r['label'] for v,r in zip(tasks,rows))==evaluation[name]['correct'],'standalone accuracy')
  for b in ('cpu','metal'):
   truth=read(HERE/f'test-{b}.json')['rows'];m=[r['margin'] for r in truth]
   err=math.sqrt(sum((r['margin']-y)**2 for r,y in zip(rows,m))/sum(y*y for y in m))
   agreement=sum(r['label']==('A' if y>=0 else 'B') for r,y in zip(rows,m))
   insist(abs(err-evaluation[name][b]['relative_margin_error'])<1e-12 and agreement==evaluation[name][b]['agreement'],'numeric comparison')
 result['normal_equation_residual']=residual
 result['cpu_metal_same_free']=sum(a['generated']==b['generated'] for split in ('pilot','fit','dev','test') for a,b in zip(read(HERE/f'{split}-cpu.json')['rows'],read(HERE/f'{split}-metal.json')['rows']))
 return result
if __name__=='__main__':
 for name,expected in read(HERE/'manifest.json').items():insist(sha(HERE/name)==expected,'changed '+name)
 insist(evidence()==read(HERE/'audit.json'),'audit differs')
 print('E3 scores, interventions, normal equations and independent predictions verified')
