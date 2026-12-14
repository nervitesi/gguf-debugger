"""Finite-difference sensitivity in a fixed 32-dimensional residual subspace."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from research.e2 import lab
from research.e2.design import ORIGINAL,sha,insist
from research.e2.lab import ROOT,CLEAN,Worker,save,read
from .design import cases
HERE=Path(__file__).resolve().parent
WORK=ROOT/'traces/ternary3'
BINARY=ROOT/'build/bin/gguf-causal'

def basis():
    q,r=np.linalg.qr(np.random.default_rng(217033).normal(size=(896,32)))
    return q*np.where(np.diag(r)<0,-1.,1.)

def derivative(scores,epsilon):
    z=np.asarray(scores,float)
    return ((z[0::2,0]-z[0::2,1])-(z[1::2,0]-z[1::2,1]))/(2*epsilon)

def agreement(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    norm=float(np.linalg.norm(a));other=float(np.linalg.norm(b))
    cosine=float(a@b/(norm*other)) if norm*other else float(norm==other)
    relative=abs(other-norm)/norm if norm else (0. if other==0 else 1e30)
    return dict(cosine=cosine,norm_relative=relative,ok=cosine>=.95 and relative<=.2)

@contextmanager
def causal(backend):
    original=lab.BIN
    lab.BIN=BINARY
    try:
        with Worker(backend,'inspect',CLEAN) as worker:yield worker
    finally:lab.BIN=original

def measure(worker,v,prefix,ids,q,eps=None):
    # The first capture obtains the true residual norm at exactly this history.
    baseline,y=worker.send(prompt=v['prompt'],replay=prefix,capture=38,readout_ids=ids)
    y=y.reshape(-1,896)[-1]
    epsilon=.01*float(np.linalg.norm(y.astype(float))) if eps is None else eps
    insist(epsilon>0,'zero residual')
    perturb=np.stack([q.T*epsilon,-q.T*epsilon],axis=1).reshape(-1,896)
    perturb=np.concatenate([np.zeros((1,896)),perturb])
    run,_=worker.send(prompt=v['prompt'],replay=prefix,capture=38,readout_ids=ids,perturbations=perturb.tolist())
    insist(run['frames']==baseline['frames'],'repeat baseline differs')
    insist(run['sham']==baseline['frames'][-1] and run['interventions'][0]==baseline['frames'][-1],'sham/zero differs')
    scores=[r['scores'] for r in run['interventions'][1:]]
    d=derivative(scores,epsilon)
    return dict(epsilon=epsilon,scores=scores,baseline=baseline['frames'][-1],sham=run['sham'],readout_ids=ids,
                input_ids=baseline['input_ids'],replay=baseline['replay'],derivatives=d.tolist()), q@d

def run():
    WORK.mkdir(parents=True,exist_ok=True)
    insist(sha(CLEAN)==ORIGINAL,'source identity')
    q=basis();directions=[];records=[];checks=[]
    signature=dict(source=ORIGINAL,native=sha(BINARY),program=sha(__file__),design=sha(HERE/'design.py'),protocol=sha(HERE/'protocol.md'))
    with causal('metal') as w:
        for i,v in enumerate(cases('calibration')):
            kinds=['eos'] if v['family']=='guard' else ['operator','eos']
            for kind in kinds:
                prefix=v['ref'] if kind=='eos' else v['left']
                file=WORK/f"sensitivity-{v['id']}-{kind}.json"
                if file.exists():
                    doc=read(file);insist(doc['signature']==signature,'sensitivity cache')
                    vec=q@np.array(doc['measure']['derivatives'])
                else:
                    r,z=w.send(prompt=v['prompt'],replay=prefix,far=v['family']=='far',logits=True)
                    z=z.reshape(-1,151936)
                    if kind=='operator':ids=r['ids']
                    else:
                        competitors=z[-1].copy();competitors[151645]=-np.inf
                        ids=[151645,int(competitors.argmax())]
                    main,vec=measure(w,v,prefix,ids,q)
                    insist(main['baseline']['top']==r['frames'][-1]['top'],'native baseline winner')
                    doc=dict(signature=signature,id=v['id'],kind=kind,measure=main)
                    if i<2:
                        half,_=measure(w,v,prefix,ids,q[:,:4],main['epsilon']/2)
                        doc['half']=half
                        doc['half_agreement']=agreement(main['derivatives'][:4],half['derivatives'])
                    save(file,doc)
                directions.append(vec);records.append(dict(id=v['id'],kind=kind,receipt=sha(file)))
                if i<2:
                    with causal('cpu') as cpu:
                        cpufile=WORK/f"sensitivity-cpu-{v['id']}-{kind}.json"
                        if not cpufile.exists():
                            control,_=measure(cpu,v,prefix,doc['measure']['readout_ids'],q[:,:4],doc['measure']['epsilon'])
                            save(cpufile,dict(signature=signature,measure=control))
                        ctrl=read(cpufile);insist(ctrl['signature']==signature,'CPU sensitivity cache')
                    checks.append(dict(id=v['id'],kind=kind,half=doc['half_agreement'],
                        cpu=agreement(doc['measure']['derivatives'][:4],ctrl['measure']['derivatives']),cpu_receipt=sha(cpufile)))
                print('sensitivity',v['id'],kind,flush=True)
    with (WORK/'sensitivities.npz').open('xb') as f:np.savez(f,directions=np.array(directions),basis=q)
    save(HERE/'sensitivity.json',dict(signature=signature,records=records,checks=checks,
        reliable=all(x['half']['ok'] and x['cpu']['ok'] for x in checks),array=sha(WORK/'sensitivities.npz')))
if __name__=='__main__':run()
