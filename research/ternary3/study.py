"""Original Qwen covariance restoration study. Run prepare before any evaluation."""
import argparse
import shutil
from pathlib import Path
import numpy as np
from gguf_debugger.reader import GGUF
from research.e2.design import ORIGINAL,sha,insist,digest
from research.e2.lab import CLEAN,ROOT,Worker,save,read,BIN
from research.e2.evaluate import sample
from research.e2.score import assess,totals
from research.ternary.study import ternary,values,columns,restored,TARGET
from research.ternary2.selection import choose
from .design import cases
HERE=Path(__file__).resolve().parent
WORK=ROOT/'traces/ternary3'
ARMS=('original','ternary','random','diagonal','covariance','protected','causal')
def signature():
    return {f:sha(HERE/f) for f in ('protocol.md','tasks.json','design.py','study.py','sensitivity.py')}
def capture(w,v):
    r,a=w.send(prompt=v['prompt'],replay=v['ref'],capture=14)
    x=a.reshape(-1,896)
    insist(len(x)==len(r['frames']),'capture frame alignment')
    return r,x

def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    insist(not (HERE/'weights.json').exists(),'already prepared')
    insist(sha(CLEAN)==ORIGINAL,'source')
    rows=[];protected=[];receipts=[]
    with Worker('cpu','inspect',CLEAN) as worker:
        for v in cases('calibration'):
            path=WORK/(v['id']+'.npz'); receipt=path.with_suffix('.json')
            if receipt.exists():
                r=read(receipt);insist(r['source']==ORIGINAL and r['signature']==signature() and r['array']==sha(path),'capture cache')
                with np.load(path) as a:x=a['x']
                frame=r['fork']
            else:
                r,x=capture(worker,v)
                frame=None if v['family']=='guard' else len(worker.tokens(v['left']))
                insist(frame is None or frame<len(x),'fork index')
                with path.open('xb') as f:np.savez(f,x=x)
                save(receipt,dict(source=ORIGINAL,signature=signature(),array=sha(path),fork=frame,response=r))
            rows.append(x);protected.append(x[-1])
            if frame is not None:protected.append(x[frame])
            receipts.append(dict(id=v['id'],receipt=sha(receipt),array=sha(path)))
            print('calibration',v['id'],len(x),flush=True)
    x=np.concatenate(rows).astype(float)
    with GGUF(CLEAN) as model:
        tensors=model.tensors(limit=1000)['items'];target=next(t for t in tensors if t['name']==TARGET)
        w=np.array(values(CLEAN,target));t,_,_=ternary(w);error=w.astype(float)-t
        dirs=np.array(protected)@w.astype(float).T
        sensitivity=read(HERE/'sensitivity.json')
        insist(sha(WORK/'sensitivities.npz')==sensitivity['array'],'sensitivities changed')
        with np.load(WORK/'sensitivities.npz') as data:causal_directions=data['directions']
        idx={'random':np.random.default_rng(217031).choice(896,64,replace=False),
             'diagonal':columns(w,t,x)[0],'covariance':choose(error,x),
             'protected':choose(error,x,directions=dirs),'causal':choose(error,x,directions=causal_directions)}
        book=dict(sensitivity=sha(HERE/'sensitivity.json'),source=ORIGINAL,signature=signature(),native=sha(BIN),captures=receipts,
                  columns={k:v.tolist() for k,v in idx.items()},artifacts={'original':ORIGINAL},calibration_states=len(x),statistics={})
        for arm in ARMS[1:]:
            z=t if arm=='ternary' else restored(w,t,idx[arm])
            path=WORK/(arm+'.gguf');insist(not path.exists(),'candidate exists')
            shutil.copyfile(CLEAN,path)
            with path.open('r+b') as out:out.seek(target['file_offset']);out.write(z.tobytes())
            # Compare every tensor payload, metadata and file bytes outside the target.
            start=target['file_offset'];end=start+z.nbytes
            with CLEAN.open('rb') as a,path.open('rb') as b:
                offset=0
                while chunk:=a.read(4*1024*1024):
                    other=b.read(len(chunk))
                    lo=max(0,start-offset);hi=min(len(chunk),end-offset)
                    if lo<hi:insist(chunk[:lo]==other[:lo] and chunk[hi:]==other[hi:],'unowned bytes')
                    else:insist(chunk==other,'unowned bytes')
                    offset+=len(chunk)
                insist(not b.read(1),'extra bytes')
            book['artifacts'][arm]=sha(path)
            book['statistics'][arm]=dict(calibration_error=float(np.linalg.norm(x@(z.astype(float)-w).T)/np.linalg.norm(x@w.astype(float).T)))
        insist(sha(CLEAN)==ORIGINAL,'source changed')
        save(HERE/'weights.json',book)
    print(book['statistics'],flush=True)

def run(backend):
    meta=read(HERE/'weights.json');insist(meta['signature']==signature() and meta['native']==sha(BIN),'frozen code')
    for arm in ARMS:
        model=CLEAN if arm=='original' else WORK/(arm+'.gguf')
        insist(sha(model)==meta['artifacts'][arm],'model identity')
        for split in ('development','test'):
            folder=WORK/split/backend/arm;folder.mkdir(parents=True,exist_ok=True)
            header=dict(signature=signature(),weights=sha(HERE/'weights.json'),model=sha(model),native=sha(BIN),tasks=digest(cases(split)),backend=backend)
            if not (folder/'header.json').exists():save(folder/'header.json',header)
            insist(read(folder/'header.json')==header,'cache header mismatch')
            rows=[]
            with Worker(backend,model=model) as worker:
                for v in cases(split):
                    f=folder/(v['id']+'.json')
                    if not f.exists():
                        row,z=sample(worker,v,True)
                        if z is not None:
                            with f.with_suffix('.f32').open('xb') as out:out.write(z.tobytes())
                        save(f,row)
                    row=read(f)
                    insist(row['id']==v['id'] and row['grade']==assess(v,row['text'],row['ended']),'cache grade')
                    if 'logits_sha256' in row:insist(sha(f.with_suffix('.f32'))==row['logits_sha256'],'cache logits')
                    rows.append(row)
                report=dict(header,arm=arm,split=split,device=worker.info,rows=rows,summary=totals(cases(split),rows))
            dest=HERE/f'{split}-{backend}-{arm}.json'
            if not dest.exists():save(dest,report)
            insist(read(dest)==report,'report changed')
            print(split,backend,arm,report['summary'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','cpu','metal']);a=p.parse_args().action
    prepare() if a=='prepare' else run(a)
