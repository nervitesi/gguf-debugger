"""Independent held-out behavioral checks of the reconstructed adapter."""
import argparse

import numpy as np

from .design import HERE, BACKENDS, cases, insist, sha
from .lab import Worker, V, preflight, read, save
from .seal import SEALED, verify_seal
from .trace import INVERSE


def compare_logits(ref, other):
    insist(ref.shape==other.shape and ref.ndim==2 and ref.shape[1]==V,'logit alignment')
    diff=ref.astype(float)-other
    return dict(n=len(ref),changed=int(np.sum(ref.argmax(1)!=other.argmax(1))),
                maximum=float(abs(diff).max()), squared=float(np.sum(diff**2)))


def measure(backend):
    key=preflight()
    key.update(seal=verify_seal(),inverse=sha(INVERSE/'inverse.gguf'),driver=sha(__file__))
    insist(key['inverse']==read(HERE/'inverse-fit.json')['output_sha256'],'inverse changed')
    dest=INVERSE/'checks'/backend
    if not (dest/'bound.json').exists():
        save(dest/'bound.json',key)
    insist(read(dest/'bound.json')==key, 'different frozen data')
    report=[]
    with Worker(backend,adapter=SEALED/'trained.gguf') as trained, \
         Worker(backend,adapter=INVERSE/'inverse.gguf') as inverse:
        for i,v in enumerate(cases('dev')):
            f=dest/(v['id']+'.json')
            if not f.exists():
                answers=[]
                fixed=[]
                for w in (trained,inverse):
                    r=w.free(v['prompt'])
                    answers.append([h['top'] for h in r['frames']])
                    ref,z=w.send(prompt=v['prompt'],replay=v['ref'],logits=True)
                    insist(r['input_ids']==ref['input_ids'],'misaligned prompt')
                    fixed.append((ref['replay'],z.reshape(-1,V)))
                insist(fixed[0][0]==fixed[1][0],'misaligned continuation')
                scores=compare_logits(fixed[0][1],fixed[1][1])
                save(f,dict(id=v['id'],trained=answers[0],inverse=answers[1],**scores))
            report.append(read(f))
            if (i+1)%8==0:
                print(backend,i+1,'/ 40',flush=True)
    stats=dict(total=sum(r['n'] for r in report),changed=sum(r['changed'] for r in report),
               max_error=max(r['maximum'] for r in report),
               same_tokens=sum(r['trained']==r['inverse'] for r in report),
               rms=(sum(r['squared'] for r in report)/sum(r['n']*V for r in report))**.5)
    print(backend,stats,flush=True)
    save(HERE/f'inverse-{backend}.json',dict(key,backend=backend,rows=report,summary=stats))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('backend',choices=BACKENDS)
    measure(p.parse_args().backend)
