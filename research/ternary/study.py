"""Frozen post-training ternary conversion and selective restoration, no optimization."""
import argparse
import hashlib
from pathlib import Path
import shutil
import numpy as np
from gguf_debugger.reader import GGUF
from research.e2.design import ORIGINAL, cases, digest, insist, sha
from research.e2.lab import CLEAN, LAB, V, Worker, preflight, read, save
from research.e2.features import data
from research.e2.observe import load
from research.e2.evaluate import sample
from research.e2.score import totals

HERE=Path(__file__).resolve().parent
WORK=LAB.parent/'ternary'
TARGET='blk.14.attn_output.weight'
ARMS=('original','ternary','selected','random','global')


def ternary(w):
    scale=np.abs(w.astype(float)).mean(axis=1,keepdims=True)
    symbols=np.clip(np.rint(w/np.where(scale==0,1,scale)),-1,1).astype('int8')
    return (symbols*scale).astype(w.dtype),symbols,scale


def columns(w,t,x,count=64):
    score=np.square(w.astype(float)-t).sum(0)*np.square(x.astype(float)).mean(0)
    return np.argsort(-score,kind='stable')[:count],score


def restored(w,t,idx):
    out=t.copy()
    out[:,idx]=w[:,idx]
    return out


def values(path,t):
    return np.memmap(path,dtype={'F16':'<f2','F32':'<f4'}[t['type']],mode='r',
                     offset=t['file_offset'],shape=tuple(t['dimensions'][::-1]))


def prepare():
    preflight(True)
    WORK.mkdir(exist_ok=True,parents=True)
    insist(not (HERE/'weights.json').exists(),'already prepared')
    _,rows=data()
    x=np.concatenate([r['x'] for r in rows])
    _,_,held=load('dev','cpu')
    held=held[:,1,14]
    with Worker('cpu','inspect',model=CLEAN) as worker:
        for v,r in zip(cases('fit')[:2],rows[:2]):
            _,a=worker.send(prompt=v['prompt'],replay=v['ref'],capture=14)
            insist(np.array_equal(a.reshape(-1,896),r['x']), 'activation origin differs')
    with GGUF(CLEAN) as model:
        ts=model.tensors(limit=1000)['items']
        target=next(t for t in ts if t['name']==TARGET)
        w=np.array(values(CLEAN,target))
        t,symbols,scale=ternary(w)
        chosen,score=columns(w,t,x)
        random=np.random.default_rng(217031).choice(w.shape[1],64,replace=False)
        variants=dict(ternary=t,selected=restored(w,t,chosen),random=restored(w,t,random))
        statistics={}
        for name,mat in variants.items():
            error=mat.astype(float)-w
            statistics[name]=dict(weight_error=float(np.linalg.norm(error)/np.linalg.norm(w.astype(float))),
                fit_error=float(np.linalg.norm(x@error.T)/np.linalg.norm(x@w.astype(float).T)),
                dev_error=float(np.linalg.norm(held@error.T)/np.linalg.norm(held@w.astype(float).T)))
        matrices=[p for p in ts if p['name'].startswith('blk.') and len(p['dimensions'])==2]
        book=dict(source=ORIGINAL,protocol=sha(HERE/'protocol.md'),program=sha(__file__),tasks=digest(cases('test')),
                  shape=list(w.shape),columns=chosen.tolist(),random=random.tolist(),scores=score.tolist(),
                  scale=scale.ravel().tolist(),zero_fraction=float((symbols==0).mean()),statistics=statistics,
                  artifacts={'original':ORIGINAL},global_matrices=len(matrices))
        with (WORK/'patch.npz').open('xb') as f:
            np.savez(f,**variants)
        book['patch']=sha(WORK/'patch.npz')
        for arm in ARMS[1:]:
            path=WORK/(arm+'.gguf')
            insist(not path.exists(),'existing candidate')
            shutil.copyfile(CLEAN,path)
            changed=[]
            with path.open('r+b') as out:
                for p in matrices if arm=='global' else [target]:
                    z=ternary(values(CLEAN,p))[0] if arm=='global' else variants[arm]
                    out.seek(p['file_offset'])
                    out.write(z.tobytes())
                    changed.append(p['name'])
            with GGUF(path) as check:
                insist(check.validate()['complete'],'bad derived model')
            book['artifacts'][arm]=sha(path)
            book[arm+'_changed']=changed
        book['source_unchanged']=sha(CLEAN)==ORIGINAL
        save(HERE/'weights.json',book)
        print(book['statistics'],flush=True)


def run(backend):
    meta=read(HERE/'weights.json')
    insist(meta['protocol']==sha(HERE/'protocol.md') and meta['program']==sha(__file__) and
           sha(CLEAN)==ORIGINAL and meta['tasks']==digest(cases('test')),'different study')
    for arm in ARMS:
        path=CLEAN if arm=='original' else WORK/(arm+'.gguf')
        insist(sha(path)==meta['artifacts'][arm],'changed model')
        folder=WORK/backend/arm
        folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        with Worker(backend,model=path) as w:
            for i,v in enumerate(cases('test')):
                f=folder/(v['id']+'.json')
                if not f.exists():
                    row,z=sample(w,v,True)
                    if z is not None:
                        with f.with_suffix('.f32').open('xb') as out:
                            out.write(z.tobytes())
                    save(f,row)
                rows.append(read(f))
                if (i+1)%16==0:print(backend,arm,i+1,flush=True)
            result=dict(arm=arm,backend=backend,device=w.info,weights=sha(HERE/'weights.json'),
                        model=sha(path),rows=rows,summary=totals(cases('test'),rows))
        dest=HERE/(backend+'-'+arm+'.json')
        if not dest.exists():save(dest,result)
        insist(read(dest)==result,'previous output differs')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','cpu','metal'])
    a=p.parse_args().action
    prepare() if a=='prepare' else run(a)
