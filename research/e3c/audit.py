"""Portable audit of source attention ranking and native head interventions."""
import json
from pathlib import Path
from research.e2.design import sha,insist
from .design import cases
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_bytes())
def evidence():
 fit=read(HERE/'attention-fit-cpu.json')['rows'];mass=[sum(v['mass'][l][h] for v in fit)/len(fit) for l in range(24) for h in range(14)]
 top=sorted(range(336),key=lambda h:(-mass[h],h))[:8]
 ranking=read(HERE/'ranking.json');insist(top==ranking['top'] and max(abs(x-y) for x,y in zip(mass,ranking['mass']))<1e-15,'ranking')
 result={'ranking':[(h//14,h%14,mass[h]) for h in top]};result['attention']={};result['routing']={}
 for split in ('fit','dev','test'):
  result['attention'][split]={}
  for backend in ('cpu','metal'):
   rows=read(HERE/f'attention-{split}-{backend}.json')['rows']
   insist([v['id'] for v in cases(split)]==[r['id'] for r in rows],'attention coverage')
   for r in rows:
    insist(0<=r['symbol_position']<len(r['tokens']) and len(r['mass'])==24 and all(len(x)==14 for x in r['mass']),'layout')
    insist(all(0<=p<=1 for layer in r['mass'] for p in layer),'probabilities')
   result['attention'][split][backend]=dict(rows=len(rows),max_trace_error=max(r['comparison']['max_absolute_difference'] for r in rows),trace_top_changes=sum(r['comparison']['baseline_argmax_token_id']!=r['comparison']['observed_argmax_token_id'] for r in rows))
 selection=read(HERE/'selection.json')
 for split in ('dev','test'):
  result['routing'][split]={}
  groups=ranking['groups'] if split=='dev' else [selection['heads']]
  for backend in ('cpu','metal'):
   doc=read(HERE/f'routing-{split}-{backend}.json');rows=doc['rows'];actions=doc['actions']
   insist(doc['signature']['groups']==groups and doc['signature']['native']==read(HERE/f'routing-dev-{backend}.json')['signature']['native'],'routing binding')
   for v,r in zip(cases(split),rows,strict=True):insist(r['id']==v['id'] and r['correct']==(r['ended'] and r['text'].strip()==v['answer']),'grade')
   stats=[]
   for i,heads in enumerate(groups):
    swap=noise=zero=preserve=0;sham=0;sham_changes=0
    for a,r in zip(actions,rows,strict=True):
     g=a['result']['head_actions'][i];insist(g['heads']==heads,'group identity')
     swap+=g['swap']['top']==a['target'];noise+=g['noise']['top']==a['target'];zero+=g['zero']['top']==r['generated'][0];preserve+=g['swap']['top']==r['generated'][0]
     sham=max(sham,max(abs(g['sham'][key]-a['result']['frames'][0][key]) for key in ('le','lt','max')))
     sham_changes+=g['sham']['top']!=r['generated'][0]
    n=len(rows);stats.append(dict(heads=heads,swap=swap,noise=noise,effect=swap-noise,zero_preserved=zero,swap_preserved=preserve,n=n,sham_max=sham,sham_changes=sham_changes,passes=swap/n>=.9 and (swap-noise)/n>=.5))
   result['routing'][split][backend]=dict(correct=sum(r['correct'] for r in rows),n=len(rows),groups=stats)
 dev=result['routing']['dev']['cpu']['groups'];index=max(range(len(dev)),key=lambda i:(dev[i]['effect'],dev[i]['swap'],-len(dev[i]['heads']),-i));insist(index==selection['index'] and dev[index]['heads']==selection['heads'],'selection')
 result['test_same_generation']=sum(a['generated']==b['generated'] for a,b in zip(read(HERE/'routing-test-cpu.json')['rows'],read(HERE/'routing-test-metal.json')['rows']))
 return result
if __name__=='__main__':
 for name,value in read(HERE/'manifest.json').items():insist(sha(HERE/name)==value,'changed '+name)
 insist(evidence()==read(HERE/'audit.json'),'audit differs')
 print('Attention ranking, causal selection, controls and confirmation verified')
