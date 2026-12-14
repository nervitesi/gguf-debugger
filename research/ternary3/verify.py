"""Portable verification of published records. No inference and no NumPy."""
from .audit import HERE,read,sha,insist,run

def verify():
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
