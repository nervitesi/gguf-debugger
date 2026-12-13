"""Small Qwen2 LoRA, serialized identically for the two E2 methods."""
import json
import math
from pathlib import Path
import struct

from .design import MODEL, insist, sha


def string(t):
    x = t.encode()
    return struct.pack('<Q', len(x)) + x


def gguf(layer, a, b):
    """Row-major A[2,896], B[896,2]. GGML's first dimension is contiguous."""
    insist(type(layer) is int and 0 <= layer < 24, 'layer')
    meta = {'general.type': 'adapter', 'general.architecture': 'qwen2', 'adapter.type': 'lora',
            'debugger.e2.base_sha256': MODEL}
    buf = bytearray(struct.pack('<4sIQQ', b'GGUF',3,2,len(meta)+1))
    for k,v in meta.items():
        buf += string(k) + struct.pack('<I',8) + string(v)
    buf += string('adapter.lora.alpha')+struct.pack('<If',6,2.)
    payload = bytearray()
    for part,values,n,m in [('a',a,896,2),('b',b,2,896)]:
        insist(len(values)==n*m and all(math.isfinite(x) for x in values), 'rank-2 F32 data')
        key = f'blk.{layer}.attn_output.weight.lora_{part}'
        buf += string(key) + struct.pack('<I2QIQ',2,n,m,0,len(payload))
        payload += struct.pack('<1792f', *values)
    buf += bytes((-len(buf))%32) + payload
    return bytes(buf)


def export(path, layer, a, b):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data = gguf(layer,a,b)
    with path.open('xb') as f:
        f.write(data)
    return sha(path)


def recover(catalog, output):
    book = json.loads(Path(catalog).read_bytes())
    for method, v in book['adapters'].items():
        insist(method in ('trained','direct','trained_placebo','direct_placebo','inverse','negative'), 'arm')
        dest = Path(output)/(method+'.gguf')
        insist(export(dest, book['layer'], v['a'],v['b'])==v['sha256'], method + ' checksum')
        print(method, v['sha256'])


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('catalog')
    p.add_argument('output')
    args=p.parse_args()
    recover(args.catalog,args.output)
