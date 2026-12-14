"""Portable audit of semantic grades and the first reference divergence."""
import argparse
from collections import Counter
from pathlib import Path
import json
from research.e2.design import ORIGINAL,END,sha,insist,digest
from research.e2.score import assess
from .design import cases
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_bytes())
def run(raw=False):
    pieces={int(k):bytes.fromhex(v) for k,v in read(HERE/'tokens.json').items()}
    tasks=cases('test');docs=[read(HERE/(b+'.json')) for b in ('cpu','metal')]
    result={}
    for backend,d in zip(('cpu','metal'),docs):
        insist(d['model']==ORIGINAL and d['protocol']==sha(HERE/'protocol.md') and d['program']==sha(HERE/'run.py') and d['design']==sha(HERE/'design.py') and d['tasks']==digest(tasks) and d['backend']==backend,'frozen binding')
        insist([r['id'] for r in d['rows']]==[v['id'] for v in tasks],'coverage')
        families={}
        for family in ('near','far','guard'):
            pairs=[(v,r) for v,r in zip(tasks,d['rows']) if v['family']==family]
            families[family]=dict(n=len(pairs),correct=sum(r['grade']['ok'] for v,r in pairs),
                ended=sum(r['ended'] for v,r in pairs),reasons=dict(Counter(r['grade']['reason'] for v,r in pairs)))
            if family!='guard':families[family]['pairs']=sum(a[1]['grade']['ok'] and b[1]['grade']['ok'] for a,b in zip(pairs[::2],pairs[1::2]))
        for v,r in zip(tasks,d['rows']):
            insist(r['grade']==assess(v,r['text'],r['ended']),'semantic grade')
            insist(b''.join(pieces[i] for i in r['reference'][:-1]).decode()==v['ref'],'reference token bytes')
            ids=r['generated'][:-1] if r['ended'] else r['generated']
            insist(b''.join(pieces[i] for i in ids).decode()==r['text'],'generated token bytes')
            idx=next((i for i,(a,b) in enumerate(zip(r['generated'],r['reference'])) if a!=b),None)
            insist(idx==r['first'] and r['reference'][-1]==END and r['positions']==len(r['reference']),'first position')
            if idx is None:insist(r['generated']==r['reference'],'incomplete prefix')
            category='alternative_correct' if r['grade']['ok'] and idx is not None else ('reference_match' if idx is None else 'failed_answer_reference_difference')
            insist(r['category']==category,'category')
            if idx is not None:
                insist(r['expected']==r['reference'][idx] and r['actual']==r['generated'][idx] and len(r['residual'])==896,'boundary')
            common=min(len(r['generated']),len(r['reference'])) if idx is None else idx+1
            insist(r['generated'][:common]==r['forced'][:common],'free replay prefix')
        failures=[r for r in d['rows'] if not r['grade']['ok']]
        stages=Counter('initial' if r['first']==0 else ('eos' if r.get('expected')==END else ('operator' if pieces[r['expected']].strip() in (b'<=',b'>=',b'<',b'>') else 'body')) for r in failures)
        result[backend]=dict(stages=dict(stages),families=families,failed=len(failures),first_histogram=dict(Counter(str(r['first']) for r in failures)),
            failed_at_first_token=[r['id'] for r in failures if r['first']==0],
            alternatives=[r['id'] for r in d['rows'] if r['category']=='alternative_correct'])
    result['same_generated']=sum(a['generated']==b['generated'] for a,b in zip(docs[0]['rows'],docs[1]['rows']))
    result['same_first']=sum(a['first']==b['first'] for a,b in zip(docs[0]['rows'],docs[1]['rows']))
    if raw:
        import numpy as np
        from research.e2.lab import ROOT
        rows=[]
        for a,b in zip(docs[0]['rows'],docs[1]['rows']):
            vectors=[]
            for backend,r in zip(('cpu','metal'),(a,b)):
                f=ROOT/'traces/firstdivergence'/backend/(r['id']+'.f32')
                insist(sha(f)==r['logits'],'raw checksum')
                z=np.fromfile(f,dtype='<f4').reshape(-1,151936)
                insist(np.isfinite(z).all() and z.argmax(1).tolist()==r['forced'],'raw values')
                if r['first'] is not None:
                    idx=r['first'];insist(float(z[idx,r['expected']]-z[idx,r['actual']])==r['margin'],'margin')
                vectors.append(z)
            rows.append(dict(id=a['id'],positions=len(vectors[0]),maxima=np.abs(vectors[0]-vectors[1]).max(1).tolist(),top_changes=int((vectors[0].argmax(1)!=vectors[1].argmax(1)).sum())))
        result['logits']=rows
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',action='store_true');p.add_argument('--record',action='store_true');a=p.parse_args();r=run(a.raw)
    if a.record:
        from research.e2.lab import save
        save(HERE/'audit.json',r)
    else:print(json.dumps(r))
