"""Verify published grading and report CPU/Metal comparisons from recorded logits."""
import argparse
import hashlib
import json
from pathlib import Path
from research.e2.design import sha,insist
from research.e2.score import assess,totals
from .design import cases
HERE=Path(__file__).resolve().parent
ARMS=('original','ternary','random','diagonal','covariance','protected','causal')
def read(p):return json.loads(Path(p).read_bytes())
def run(raw=False):
    meta=read(HERE/'weights.json');result={}
    insist(all(sha(HERE/k)==v for k,v in meta['signature'].items()),'frozen study changed')
    for split in ('development','test'):
        result[split]={}
        for arm in ARMS:
            docs=[read(HERE/f'{split}-{b}-{arm}.json') for b in ('cpu','metal')]
            for b,d in zip(('cpu','metal'),docs):
                insist(d['model']==meta['artifacts'][arm] and d['weights']==sha(HERE/'weights.json') and d['signature']==meta['signature'] and d['native']==meta['native'],'binding')
                insist(d['summary']==totals(cases(split),d['rows']),'summary')
                for v,r in zip(cases(split),d['rows'],strict=True):
                    insist(r['grade']==assess(v,r['text'],r['ended']),'grade')
            info=dict(cpu=docs[0]['summary'],metal=docs[1]['summary'],
                identical=sum(a['generated']==b['generated'] for a,b in zip(docs[0]['rows'],docs[1]['rows'])))
            for backend,d in zip(('cpu','metal'),docs):
                original=read(HERE/f'{split}-{backend}-original.json')['rows']
                transitions={k:[] for k in ('gained','lost','first_difference')}
                for a,b in zip(original,d['rows']):
                    if a['grade']['ok'] and not b['grade']['ok']:transitions['lost'].append(a['id'])
                    if not a['grade']['ok'] and b['grade']['ok']:transitions['gained'].append(a['id'])
                    first=next((i for i,(x,y) in enumerate(zip(a['generated'],b['generated'])) if x!=y),None)
                    if first is None and len(a['generated'])!=len(b['generated']):first=min(len(a['generated']),len(b['generated']))
                    transitions['first_difference'].append([a['id'],first])
                info[backend+'_transitions']=transitions
            if raw:
                import numpy as np
                from research.e2.lab import ROOT,V
                rows=[]
                for a,b in zip(docs[0]['rows'],docs[1]['rows']):
                    if 'logits_sha256' not in a:continue
                    data=[]
                    for backend,r in zip(('cpu','metal'),(a,b)):
                        f=ROOT/'traces/ternary3'/split/backend/arm/(r['id']+'.f32')
                        insist(sha(f)==r['logits_sha256'],'raw hash')
                        z=np.fromfile(f,dtype='<f4').reshape(-1,V)
                        insist(np.isfinite(z).all() and z.argmax(1).tolist()==r['forced'],'raw logits')
                        data.append(z)
                    rows.append(dict(id=a['id'],positions=len(data[0]),max_error=float(np.abs(data[0]-data[1]).max()),
                                     top_changes=int((data[0].argmax(1)!=data[1].argmax(1)).sum()),
                                     per_position_max_error=np.abs(data[0]-data[1]).max(1).tolist()))
                info['logits']=rows
            info['success']={}
            for backend,d in zip(('cpu','metal'),docs):
                refs={name:read(HERE/f'{split}-{backend}-{name}.json') for name in ('original','ternary','random','diagonal','covariance','protected')}
                candidate={r['id']:r for r in d['rows']}
                preserved=all(not r['grade']['ok'] or candidate[r['id']]['grade']['ok'] for ref in refs.values() for r in ref['rows'])
                more_pairs=all(sum(d['summary'][f]['pairs'] for f in ('near','far'))>sum(ref['summary'][f]['pairs'] for f in ('near','far')) for name,ref in refs.items() if name!='original' and name!=arm)
                info['success'][backend]=preserved and more_pairs and (arm!='causal' or read(HERE/'sensitivity.json')['reliable'])
            result[split][arm]=info
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',action='store_true');p.add_argument('--record',action='store_true');a=p.parse_args()
    r=run(a.raw)
    if a.record:
        from research.e2.lab import save
        save(HERE/'audit.json',r)
    else:print(json.dumps(r,ensure_ascii=False))
