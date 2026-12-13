"""Walk backwards from native logits to the first changed residual and its low-rank inputs."""
import struct

import numpy as np

from gguf_debugger.reader import GGUF
from .design import HERE, BACKENDS, END, cases, insist, sha
from .factors import tensor
from .inverse_eval import compare_logits
from .lab import BASE, N, V, W, preflight, read, save
from .seal import SEALED, verify_seal
from .trace import INVERSE, X, Y, LAYER, NATIVE, capture


def dictionary(needed):
    visible=[*range(33,127),*range(161,173),*range(174,256)]
    inv={chr(i):i for i in visible}
    inv.update({chr(256+k):v for k,v in enumerate(i for i in range(256) if i not in visible)})
    with GGUF(BASE) as f:
        kind,start,end=f.metadata_value_ranges()['tokenizer.ggml.tokens']
    with BASE.open('rb') as f:
        f.seek(start)
        entry,n=struct.unpack('<IQ',f.read(12))
        insist((kind,entry,n)==(9,8,V),'vocabulary')
        out={}
        for i in range(n):
            size,=struct.unpack('<Q',f.read(8))
            insist(0<size<=end-f.tell(),'token size')
            if i in needed:
                p=f.read(size).decode()
                out[i]=bytes(inv[ch] for ch in p) if i<151643 else p.encode()
            else:
                f.seek(size,1)
    insist(set(out)==needed and out[END]==b'<|im_end|>','token table')
    return out


def rms(z):
    return np.sqrt(np.mean(np.asarray(z,dtype=float)**2,axis=-1))


def reduce_trace(base, run, params, wo, scale):
    count=len(run['logits'])
    insist(base['tokens']==run['tokens'] and np.array_equal(base[X],run[X]),'unaligned state')
    before=np.stack([base[f'l_out-{i}'][-count:] for i in range(N)],axis=1).astype(float)
    now=np.stack([run[f'l_out-{i}'][-count:] for i in range(N)],axis=1).astype(float)
    insist(np.array_equal(before[:,:LAYER],now[:,:LAYER]), 'unexpected earlier effect')
    residual=run[Y][-count:].astype(float)-base[Y][-count:]
    inputs=run[X][-count:].astype(float)
    ab=np.zeros((count,2))
    if params is not None:
        ab=inputs @ np.array(params['a']).reshape(2,W).T
        predicted=ab @ np.array(params['b']).reshape(W,2).T
    else:
        predicted=np.zeros_like(inputs)
    normal=now/np.sqrt(np.mean(now**2,axis=2,keepdims=True)+1e-6)*scale
    lens=normal @ wo
    row=run['logits']
    gap=row[:,2651].astype(float)-row[:,366]
    return dict(receipt=run['receipt'],n=count,trace_abs=run['trace_error'],
                trace_changed=run['trace_top_changes'],winner=row.argmax(axis=1).tolist(),
                gap=gap.tolist(),lens=lens.tolist(),final_lens_error=float(abs(lens[:,-1]-gap).max()),
                layer_rms=rms(now).tolist(),change_rms=rms(now-before).tolist(),
                head_rms=rms(inputs.reshape(-1,14,64)).tolist(),coeff=ab.tolist(),
                projection_rms=rms(residual).tolist(),projection_max_error=float(abs(predicted-residual).max()))


def measure():
    bound=dict(preflight(),sealed=verify_seal(),trace=sha(NATIVE))
    main=read(HERE/'weights.json')['adapters']
    rev=read(HERE/'inverse-weights.json')['adapters']
    adapters=dict(v134=[],direct=[SEALED/'direct.gguf'],trained=[SEALED/'trained.gguf'],
                  inverse=[INVERSE/'inverse.gguf'],undo=[SEALED/'trained.gguf',INVERSE/'negative.gguf'])
    for k in ('inverse','negative'):
        insist(sha(INVERSE/(k+'.gguf'))==rev[k]['sha256'],'secondary adapter')
    with GGUF(BASE) as f:
        scale=tensor(f,'output_norm.weight').astype(float)
        head=tensor(f,'output.weight')
        wo=head[2651].astype(float)-head[366]
    needed={END}
    pairs={}
    for v in cases('dev')[:2]:
        models={}
        for backend in BACKENDS:
            raw={}
            part={}
            for arm,files in adapters.items():
                root=INVERSE/'detailed'/backend/arm
                r=capture(v,root,backend,files,True)
                raw[arm]=r
                expected=(main|rev).get(arm)
                item=reduce_trace(raw['v134'],r,expected,wo,scale)
                needed.update(item['winner'])
                ref=r['tokens'][r['prompt_n']:]+[END]
                needed.update(ref)
                part[arm]=item
                print(v['id'],backend,arm,item['n'],item['trace_abs'],item['projection_max_error'],flush=True)
            controls={a:compare_logits(raw[b]['logits'],raw[a]['logits'])
                      for a,b in [('inverse','trained'),('undo','v134'),('trained','v134'),('direct','v134')]}
            models[backend]=dict(arms=part,comparison=controls,ref=ref)
        insist(models['cpu']['ref']==models['metal']['ref'],'reference tokens')
        pairs[v['id']]=models
    table=dictionary(needed)
    for v in cases('dev')[:2]:
        ref=pairs[v['id']]['cpu']['ref']
        insist(b''.join(table[i] for i in ref[:-1]).decode()==v['ref'],'reference bytes')
    save(HERE/'paths.json',dict(bound,pairs=pairs,pieces={str(i):p.hex() for i,p in table.items()}))


if __name__ == '__main__':
    measure()
