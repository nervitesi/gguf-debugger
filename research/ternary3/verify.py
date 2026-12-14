"""Portable verification of published records. No inference and no NumPy."""
from .audit import HERE,read,sha,insist,run
import hashlib
import math
from research.e2.design import encoded

def agreement(a,b):
    n=math.sqrt(sum(x*x for x in a));m=math.sqrt(sum(x*x for x in b))
    cosine=sum(x*y for x,y in zip(a,b))/(n*m) if n*m else float(n==m)
    relative=abs(m-n)/n if n else (0. if m==0 else 1e30)
    return dict(cosine=cosine,norm_relative=relative,ok=cosine>=.95 and relative<=.2)

def check_sensitivities():
    meta=read(HERE/'sensitivity.json');rows=read(HERE/'sensitivity-rows.json')
    insist(len(meta['records'])==40 and len(meta['checks'])==4,'sensitivity coverage')
    for r in meta['records']:
        name=f"sensitivity-{r['id']}-{r['kind']}.json";doc=rows[name]
        insist(hashlib.sha256(encoded(doc)+b'\n').hexdigest()==r['receipt'],'sensitivity receipt')
        insist(doc['signature']==meta['signature'],'sensitivity signature')
        for field in ('measure','half'):
            if field not in doc:continue
            v=doc[field];scores=v['scores'];eps=v['epsilon']
            d=[((a[0]-a[1])-(b[0]-b[1]))/(2*eps) for a,b in zip(scores[::2],scores[1::2])]
            insist(d==v['derivatives'],'finite difference recomputation')
            insist(v['baseline']==v['sham'],'sham drift')
    for check in meta['checks']:
        doc=rows[f"sensitivity-{check['id']}-{check['kind']}.json"]
        cpu=rows[f"sensitivity-cpu-{check['id']}-{check['kind']}.json"]
        insist(hashlib.sha256(encoded(cpu)+b'\n').hexdigest()==check['cpu_receipt'],'cpu sensitivity receipt')
        for key,other in [('half',doc['half']),('cpu',cpu['measure'])]:
            actual=agreement(doc['measure']['derivatives'][:4],other['derivatives'])
            insist(actual['ok']==check[key]['ok'] and abs(actual['cosine']-check[key]['cosine'])<1e-12 and abs(actual['norm_relative']-check[key]['norm_relative'])<1e-12,'reliability calculation')
    insist(meta['reliable']==all(x['half']['ok'] and x['cpu']['ok'] for x in meta['checks']),'reliability verdict')
    native=read(HERE/'native-checks.json')
    insist(len(native['results'])==8 and native['ok'] and all(x['baseline_max_error']==0 and x['residual_identity_max_error']<.001 for x in native['results']),'native control')
    return True

def verify():
    check_sensitivities()
    manifest=read(HERE/'manifest.json')
    for path,expected in read(HERE/'environment.json')['dependencies'].items():
        insist(sha(HERE.parents[1]/path)==expected,'changed dependency '+path)
    for path,expected in manifest.items():
        insist(sha(HERE/path)==expected,'changed published file '+path)
    insist(read(HERE/'weights.json')['sensitivity']==sha(HERE/'sensitivity.json'),'sensitivity binding')
    observed=run()
    recorded=read(HERE/'audit.json')
    for split,arms in observed.items():
        for arm,info in arms.items():
            previous=dict(recorded[split][arm]);previous.pop('logits')
            insist(previous==info,'recorded audit differs')
    trace=read(HERE/'tracing.json')
    insist(trace['weights']==sha(HERE/'weights.json'),'tracing weights')
    for arms in trace['results'].values():
        for rows in arms.values():
            insist(all(r['max_error']==0 and r['top_changes']==0 for r in rows),'tracing interference')
    print('Published hashes, grades, transitions and tracing controls verified')
    return True
if __name__=='__main__':verify()
