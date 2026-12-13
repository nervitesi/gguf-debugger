"""Reopen all forced step logit sidecars. Reduction includes every vocabulary entry."""
import argparse
import hashlib
import math

import numpy as np

from .backward import dictionary
from .design import HERE, ARMS, BACKENDS, END, insist, sha
from .lab import LAB, V, preflight, read, save
from .seal import verify_seal


def vector(backend,arm,row):
    path=LAB/'test'/backend/arm/(row['id']+'.f32')
    data=path.read_bytes()
    insist(hashlib.sha256(data).hexdigest()==row['logits_sha256'],'different logit data')
    z=np.frombuffer(data,'<f4').reshape(-1,V)
    insist(np.isfinite(z).all() and z.argmax(axis=1).tolist()==row['forced'],'top or nonfinite')
    insist(z[-1,row['operators']].astype(float).tolist()==[row['le'],row['lt']], 'operator scores')
    return z


def audit():
    bound=dict(preflight(True),seal=verify_seal())
    wanted={END}
    arms={}
    for arm in ARMS:
        inputs=[read(HERE/'runs'/f'{backend}-{arm}.json') for backend in BACKENDS]
        pairs=[]
        for a,b in zip(*(s['rows'] for s in inputs),strict=True):
            insist(a['id']==b['id'] and a['prompt_tokens']==b['prompt_tokens'],'case alignment')
            for r in (a,b):
                for key in ('generated','left','forced','operators'):
                    wanted.update(r.get(key,[]))
            if 'forced' not in a:
                continue
            insist(a['left']==b['left'] and a['operators']==b['operators'],'forced prefix')
            x,y=[vector(k,arm,v) for k,v in zip(BACKENDS,(a,b))]
            diff=x.astype(float)-y
            pairs.append(dict(id=a['id'],maxima=np.abs(diff).max(1).tolist(),
                              squared=np.einsum('ij,ij->i',diff,diff).tolist(),
                              winners=int(np.sum(x.argmax(1)!=y.argmax(1)))))
        arms[arm]=pairs
        print(arm,'aligned frames',sum(len(p['maxima']) for p in pairs),flush=True)
    vocab=dictionary(wanted)
    pieces={str(k):v.hex() for k,v in vocab.items()}
    return dict(bound,arms=arms,pieces=pieces)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    target=HERE/'backend.json'
    r=audit()
    if a.check:
        insist(read(target)==r,'backend audit changed')
    else:
        save(target,r)
    print(sha(target))
