"""Record the aligned inputs of the chosen O projection on the fit split only."""
import numpy as np

from .design import HERE, END, cases, example, digest, insist, sha
from .lab import LAB, W, Worker, preflight, read, save

DST = LAB/'fit'


def collect():
    header = dict(preflight(), decision=sha(HERE/'dev-cpu.json'), collector=sha(__file__))
    layer = read(HERE/'dev-cpu.json')['layer']
    DST.mkdir(parents=True,exist_ok=True)
    if not (DST/'header.json').exists():
        save(DST/'header.json',header)
    insist(header==read(DST/'header.json'), 'fit inputs changed')
    records = {}
    with Worker('cpu','inspect') as runner:
        for i,v in enumerate(cases('fit')):
            stem = v['id']
            path = DST/(stem+'.json')
            if not path.exists():
                raw,x = runner.send(prompt=v['prompt'],replay=v['ref'],capture=layer)
                ref = raw['replay']+[END]
                x = x.reshape(len(ref),W)
                demo, pos = None, -1
                if v['family']=='near':
                    demo,other = runner.send(prompt=example(v),replay=v['ref'],capture=layer)
                    insist(demo['replay']==raw['replay'], 'reference changed')
                    other = other.reshape(len(ref),W)
                    left = runner.tokens(v['left'])
                    pos = len(left)
                    insist(ref[:pos]==left and ref[pos]==raw['ids'][v['side']], 'wrong alignment')
                else:
                    other=x
                states = DST/(stem+'.npz')
                with states.open('xb') as f:
                    np.savez(f,x=x,example=other)
                save(path,dict(id=stem,tokens=raw['input_ids'],ref=ref,pos=pos,frames=raw['frames'],
                               example_run=digest(demo),state_sha256=sha(states)))
            records[stem]=sha(path)
            if (i+1)%8==0:
                print(i+1, 'of 112',flush=True)
    save(DST/'receipt.json',dict(layer=layer,files=records,header=sha(DST/'header.json')))


def data():
    manifest = read(DST/'receipt.json')
    insist(manifest['header']==sha(DST/'header.json') and
           read(DST/'header.json')['decision']==sha(HERE/'dev-cpu.json'), 'changed fit header')
    layer = manifest['layer']
    insist(layer==read(HERE/'dev-cpu.json')['layer'], 'wrong layer')
    rows = []
    for v in cases('fit'):
        key = v['id']
        f = DST/(key+'.json')
        insist(sha(f)==manifest['files'][key], 'fit capture')
        r = read(f)
        path = DST/(key+'.npz')
        insist(r['id']==key and r['state_sha256']==sha(path), 'fit checkpoint')
        with np.load(path,allow_pickle=False) as arrays:
            rows.append(dict(r, x=arrays['x'], example=arrays['example']))
    return layer,rows


if __name__ == '__main__':
    collect()
