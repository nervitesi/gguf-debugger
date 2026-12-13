"""Portable scoring of published tokens, plus local verification of all raw logits."""
import argparse
import hashlib
from pathlib import Path
import math
from research.e2.design import cases, digest, encoded, insist, sha, ORIGINAL
from research.e2.score import assess, totals, compare
from research.e2.verify import read as oldread

HERE=Path(__file__).resolve().parent
ARMS=('original','ternary','selected','random','global')

def read(name):
    import json
    return json.loads((HERE/name).read_bytes())

def audit():
    book=read('weights.json')
    insist(book['program']==sha(HERE/'study.py') and book['protocol']==sha(HERE/'protocol.md')
           and book['source']==ORIGINAL and book['source_unchanged'] and book['tasks']==digest(cases('test')),
           'registration')
    pieces={int(k):bytes.fromhex(v) for k,v in read('logits.json')['pieces'].items()}
    insist(book['shape']==[896,896] and len(book['columns'])==len(book['random'])==64
           and len(set(book['random']))==64 and all(0<=i<896 for i in book['random'])
           and book['columns']==sorted(range(896),key=lambda i:(-book['scores'][i],i))[:64],
           'column selection')
    tensors=read('tensors.json')
    for arm in ARMS[1:]:
        insist(tensors[arm]['sha256']==book['artifacts'][arm] and
               tensors[arm]['changed']==book[arm+'_changed'] and
               len(tensors[arm]['changed'])==(168 if arm=='global' else 1),'tensor boundaries')
    tracing=read('tracing.json')
    insist(tracing['weights']==sha(HERE/'weights.json'),'tracing binding')
    insist(all(x['rows']==14 and x['max_error']==0 and x['top_changes']==0
               for b in tracing['results'].values() for a in b.values() for x in a),'tracing parity')
    output={}
    rows={}
    for b in ('cpu','metal'):
        rows[b]={}
        output[b]={}
        for a in ARMS:
            r=read(b+'-'+a+'.json')
            insist(r['arm']==a and r['backend']==b and r['model']==book['artifacts'][a]
                   and r['weights']==sha(HERE/'weights.json') and
                   r['device']==dict(adapter=False,mode='plain',device='CPU' if b=='cpu' else 'MTL0'), 'run')
            for v,z in zip(cases('test'),r['rows'],strict=True):
                ids=z['generated']
                insist(z['id']==v['id'] and 0<len(ids)<=64 and 151645 not in ids[:-1]
                       and (ids[-1]==151645)==z['ended'] and (z['ended'] or len(ids)==64),'stop')
                text=b''.join(pieces[i] for i in ids if i!=151645).decode('utf8','replace')
                insist(text==z['text'] and assess(v,text,z['ended'])==z['grade'],'grade')
                if v['family']!='guard':
                    insist(len(z['forced'])==len(z['left'])+1 and z['gap']==z['le']-z['lt']
                           and z['prefix']==(ids[:len(z['left'])]==z['left'])
                           and z['correct']==(z['forced'][-1]==z['operators'][v['side']]),'fork')
            insist(totals(cases('test'),r['rows'])==r['summary'],'summary')
            output[b][a]=r['summary']
            rows[b][a]=r['rows']
        output[b]['comparisons']={a:{family:compare(cases('test'),rows[b][a],rows[b]['original'],family)
                                    for family in ('near','far','guard')} for a in ARMS[1:]}
        output[b]['original_E2_differences']=[x['id'] for x,y in zip(rows[b]['original'],
                oldread('runs/'+b+'-original.json')['rows'],strict=True) if x['generated']!=y['generated']]
    agreement={}
    log=read('logits.json')
    for a in ARMS:
        different=[x['id'] for x,y in zip(rows['cpu'][a],rows['metal'][a],strict=True) if x['generated']!=y['generated']]
        changed=sum(sum(x!=y for x,y in zip(c['forced'],m['forced'],strict=True))
                    for c,m in zip(rows['cpu'][a],rows['metal'][a],strict=True) if 'forced' in c)
        insist(changed==log['arms'][a]['top_changes'],'top agreement')
        steps=log['arms'][a]['steps']
        insist(sum(len(s['maxima']) for s in steps)==log['arms'][a]['frames'] and
               sum(s['changed'] for s in steps)==changed and
               max(max(s['maxima']) for s in steps)==log['arms'][a]['max_error'] and
               log['arms'][a]['logit_pairs']==151936*log['arms'][a]['frames'],'logit reduction')
        agreement[a]=dict(free_differences=different,**log['arms'][a])
    return dict(weights=sha(HERE/'weights.json'),scores=output,agreement=agreement,
                files={p.name:sha(p) for p in HERE.glob('*') if p.suffix in ('.json','.py') and p.name!='audit.json'})

def raw():
    import numpy as np
    from research.e2.lab import LAB, V
    from research.e2.backward import dictionary
    arms={}
    wanted={151645}
    for a in ARMS:
        total=changes=0
        peak=0.
        frames=[]
        for c,m in zip(read('cpu-'+a+'.json')['rows'],read('metal-'+a+'.json')['rows'],strict=True):
            for r in (c,m):
                for k in ('generated','forced','left','operators'):wanted.update(r.get(k,[]))
            if 'forced' not in c:continue
            z=[]
            for b,r in [('cpu',c),('metal',m)]:
                p=LAB.parent/'ternary'/b/a/(r['id']+'.f32')
                insist(sha(p)==r['logits_sha256'],'raw checksum')
                x=np.fromfile(p,'<f4').reshape(-1,V)
                insist(np.isfinite(x).all() and x.argmax(1).tolist()==r['forced'],'raw scores')
                z.append(x)
            d=np.abs(z[0].astype(float)-z[1])
            maximum=d.max(1).tolist()
            top=int(np.sum(z[0].argmax(1)!=z[1].argmax(1)))
            frames.append(dict(id=c['id'],maxima=maximum,changed=top))
            total+=len(d);changes+=top;peak=max(peak,max(maximum))
        arms[a]=dict(frames=total,logit_pairs=total*V,max_error=peak,top_changes=changes,steps=frames)
    return dict(arms=arms,pieces={str(k):v.hex() for k,v in dictionary(wanted).items()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',action='store_true')
    p.add_argument('--check-raw',action='store_true')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    def save(path,obj):
        with path.open('xb') as f:
            f.write(encoded(obj)+b'\n')
    if args.raw or args.check_raw:
        measured=raw()
        if args.check_raw:
            insist(measured==read('logits.json'),'raw logit audit changed')
            print('All raw logits verified')
        else:
            save(HERE/'logits.json',measured)
    else:
        result=audit()
        if args.record:save(HERE/'audit.json',result)
        else:insist(result==read('audit.json'),'audit changed')
        print('Ternary verified',sha(HERE/'audit.json'))
        for b in ('cpu','metal'):
            print(b,{a:{k:(v['functions'],v.get('pairs')) for k,v in result['scores'][b][a].items()} for a in ARMS})
