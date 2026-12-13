"""Recreate the already chosen E2 probe from the original fit split only."""
import numpy as np

from ..design import HERE, insist, sha
from ..lab import W, preflight, read, save
from ..localize import labels, ridge
from ..observe import load, location
from ..seal import verify_seal
from ..trace import NATIVE
from .design import ROOT, partitions


def calculate():
    cfg = read(HERE/'weights.json')
    layer = cfg['layer']
    tasks, _, x = load('fit', 'cpu')
    y = labels(len(tasks))[:, 0]
    insist(len(tasks)==96 and layer==14 and len(cfg['detector'])==W and
           all((1-2*v['side'])==value for v,value in zip(tasks,y,strict=True)), 'probe design')
    w, intercept = ridge(x[:,1,layer], y)
    return dict(layer=layer, coefficients=w.tolist(), intercept=float(intercept),
                detector=cfg['detector'], detector_intercept=cfg['intercept'],
                training=sha(location('fit','cpu')/'receipt.json'),
                adapter=cfg['adapters']['trained']['sha256'])


def freeze():
    src = preflight()
    params = calculate()
    insist(np.isfinite(params['coefficients']).all() and len(params['coefficients'])==896, 'probe weights')
    registration = dict(src, trace=sha(NATIVE), seal=verify_seal(), closure=sha(HERE/'closure.json'),
                        files={p:sha(ROOT/p) for p in ['fit.py','design.py','protocol.md','policy.py']},
                        tasks=partitions(), params=params)
    print(save(ROOT/'frozen.json', registration))


if __name__ == '__main__':
    freeze()
