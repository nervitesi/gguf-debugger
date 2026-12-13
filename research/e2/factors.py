"""Numerics shared by the fit arms. Inputs are frozen Qwen GGUF tensors."""
import numpy as np

from gguf_debugger.reader import GGUF
from .adapter import export
from .design import insist
from .lab import BASE, LAB, W, save

POOL = LAB/'candidates'


def tensor(f, name):
    item = f.tensor(name)
    return np.memmap(BASE,dtype={'F16':'<f2','F32':'<f4'}[item['type']], mode='r',
                     offset=item['file_offset'],shape=tuple(item['dimensions'][::-1]))


def write_candidate(name, layer, a, b, metrics):
    insist(a.shape==(2,W) and b.shape==(W,2), 'factor shapes')
    x,y = [np.asarray(z,dtype='<f4').ravel().tolist() for z in [a,b]]
    fingerprint = export(POOL/(name+'.gguf'),layer,x,y)
    save(POOL/(name+'.json'),dict(layer=layer,a=x,b=y,metrics=metrics,sha256=fingerprint))
    return fingerprint
