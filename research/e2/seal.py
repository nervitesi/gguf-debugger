"""Lock the two selected GGUFs, two norm-matched placebos and a shared gate before test."""
import argparse
import hashlib

import numpy as np

from .adapter import gguf
from .design import HERE, REPO, METHODS, SEED, insist, sha
from .factors import POOL
from .lab import LAB, W, preflight, read, save
from .score import selection

SEALED = LAB/'sealed'
FILES = ('adapter.py','design.py','direct.py','evaluate.py','factors.py','features.py','lab.py',
         'localize.py','observe.py','score.py','seal.py','train.py','protocol.md','secondary.md',
         'registration.json','dev-cpu.json','direct-fit.json','trained-fit.json','development.json',
         'weights.json','heads.py','heads-dev.json')


def plan():
    dev = read(HERE/'development.json')
    layer = read(HERE/'dev-cpu.json')['layer']
    detector = read(LAB/'detector.json')
    insist(sha(LAB/'detector.json')==read(HERE/'direct-fit.json')['detector']['sha256'], 'detector')
    book = dict(layer=layer,rank=2,alpha=2,adapters={},detector=detector['detector'],
                intercept=detector['intercept'])
    rng = np.random.default_rng(SEED+7)
    for k in METHODS:
        best = max((k+'-'+str(i) for i in range(3)),key=lambda a:selection(dev['arms'][a]['summary']))
        insist(best==dev['chosen'][k], 'selection')
        candidate = read(POOL/(best+'.json'))
        insist(candidate['layer']==layer and
               candidate['sha256']==sha(POOL/(best+'.gguf'))==read(HERE/(k+'-fit.json'))['candidates'][best]['sha256'],
               'selected GGUF')
        a,b = candidate['a'],np.array(candidate['b']).reshape(W,2)
        placebo = b[rng.permutation(W)]*rng.choice([-1,1],(W,1))
        insist(np.allclose(b.T@b,placebo.T@placebo,atol=1e-10,rtol=1e-10), 'placebo Gram')
        for name,mat in [(k,b),(k+'_placebo',placebo)]:
            data = gguf(layer,a,mat.ravel())
            key = hashlib.sha256(data).hexdigest()
            if name==k:
                insist(key==candidate['sha256'], 'wrong factors')
            book['adapters'][name] = dict(a=a,b=mat.ravel().tolist(),sha256=key)
    return book


def files(book):
    out = {}
    for arm,ab in book['adapters'].items():
        out[arm+'.gguf'] = gguf(book['layer'],ab['a'],ab['b'])
        if arm in METHODS:
            from .design import encoded
            out[arm+'_gate.json'] = encoded(dict(layer=book['layer'],detector=book['detector'],
                                                intercept=book['intercept'],a=ab['a'],b=ab['b']))+b'\n'
    return out


def materialize(book):
    SEALED.mkdir(parents=True,exist_ok=True)
    for fn,blob in files(book).items():
        dest = SEALED/fn
        if not dest.exists():
            with dest.open('xb') as f:
                f.write(blob)
        insist(dest.read_bytes()==blob,'different file '+fn)


def freeze():
    bound = preflight(True)
    book = plan()
    materialize(book)
    save(HERE/'weights.json',book)
    checks = {f:sha(HERE/f) for f in FILES}
    checks['../../native/e2.cpp']=sha(REPO/'native/e2.cpp')
    checks['../e1/score.py']=sha(HERE.parent/'e1/score.py')
    save(HERE/'seal.json',dict(bound,files=checks,
         artifacts={fn:sha(SEALED/fn) for fn in files(book)}))
    print(verify_seal())


def verify_seal():
    meta = read(HERE/'seal.json')
    from .lab import BIN
    insist(meta['native_sha256']==sha(BIN),'native worker changed')
    for f,checksum in meta['files'].items():
        insist(sha(HERE/f)==checksum, 'frozen input '+f)
    for f,checksum in meta['artifacts'].items():
        insist(sha(SEALED/f)==checksum, 'frozen file '+f)
    return sha(HERE/'seal.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--restore',action='store_true',help='restore both GGUFs, placebos and gates from public weights')
    args=p.parse_args()
    if args.restore:
        materialize(read(HERE/'weights.json'))
    else:
        freeze()
