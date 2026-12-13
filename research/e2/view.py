"""Build the portable E2 viewer from published measurements only."""
import argparse
import json
from pathlib import Path

from .design import HERE, END, encoded, insist, sha


def read(name):
    return json.loads((HERE/name).read_bytes())


def shorten(v):
    if isinstance(v,float):
        return float(f'{v:.7g}')
    if isinstance(v,dict):
        return {k:shorten(x) for k,x in v.items()}
    if isinstance(v,list):
        return [shorten(x) for x in v]
    return v


def payload():
    source=read('paths.json')
    parts={}
    for pair,backends in source['pairs'].items():
        key=pair.rsplit('-',1)[-1]
        parts[key]={}
        for backend,r in backends.items():
            items={}
            for arm,data in r['arms'].items():
                items[arm]={k:data[k] for k in ('winner','gap','lens','layer_rms','change_rms',
                                                'head_rms','coeff','projection_rms')}
            parts[key][backend]=dict(ref=r['ref'],arms=items)
    pieces={k:bytes.fromhex(v).decode() if int(k)!=END else 'fine' for k,v in source['pieces'].items()}
    atlas={}
    for key in ['dev-cpu','test-cpu','test-metal']:
        a=read(key+'.json')
        cases=a['ids']
        out=[]
        for n in a['nodes']:
            p=n['patch']
            effects=[(1-2*(i%2))*(g-h) for i,(g,h) in enumerate(zip(a['gaps'],p['swapped'],strict=True))]
            by_words=[]
            for w in ['0','1']:
                d=[x for c,x in zip(cases,effects) if c.split('-')[3][0]==w]
                by_words.append(dict(mean=sum(d)/len(d),both=sum(x>0 and y>0 for x,y in zip(d[::2],d[1::2]))))
            out.append(dict(first=p['first'],second=p['second'],raw=p['toward'],null=p['random'],
                            effect=p['effect'],both=p['both'],cross=p['changed_sign'],
                            accuracy=n['fork']['accuracy'],order=n['fork']['order'],by_words=by_words))
        atlas[key]=dict(n=len(cases),nodes=out)
    heads={k:read('heads-'+k+'.json') for k in ('dev','test')}
    heads={k:[dict(effect=h['effect'],both=h['both']) for h in r['heads']] for k,r in heads.items()}
    return shorten(dict(pairs=parts,pieces=pieces,atlas=atlas,heads=heads))


def html():
    src=(HERE/'atlas-template.html').read_text()
    insist(src.count('@@E2@@')==1,'template')
    data=encoded(payload()).decode().replace('<',r'\u003c')
    return src.replace('@@E2@@',data)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path,default=HERE/'atlas.html')
    a=p.parse_args()
    if a.check:
        insist(a.out.read_text()==html(),'viewer out of date')
    else:
        a.out.write_text(html())
    print(sha(a.out))
