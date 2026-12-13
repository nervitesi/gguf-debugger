"""Publish only the original fit states used by this probe, as little-endian F32."""
import base64

from ..design import digest, insist, sha
from ..lab import read, save
from ..observe import load, location
from .design import ROOT
from .fit import calculate


def export():
    cfg = read(ROOT/'frozen.json')
    f, rows, states = load('fit','cpu')
    insist(calculate()==cfg['params'] and sha(location('fit','cpu')/'receipt.json')==cfg['params']['training'],
           'different fit')
    layer = cfg['params']['layer']
    data = [dict(id=v['id'], prompt=digest(v['prompt']), source=row['state_sha256'],
                 x=base64.b64encode(state[1,layer].astype('<f4').tobytes()).decode())
            for v,row,state in zip(f,rows,states,strict=True)]
    print(save(ROOT/'fit-x.json',dict(frozen=sha(ROOT/'frozen.json'),records=data)))


if __name__ == '__main__':
    export()
