"""Secondary, post-selection: decompose a donor intervention by changing one head."""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from .design import HERE, insist, sha
from .lab import W, preflight, read, save
from .observe import load
from .train import Qwen


@torch.no_grad()
def analyze(split,device):
    receipt=preflight()
    if split=='test':
        from .seal import verify_seal
        receipt['sealed']=verify_seal()
    atlas = read(HERE/f'{split}-cpu.json')
    layer = atlas['layer']
    tasks,rows,_ = load(split,'cpu')
    ids = [r['input_ids']+r['replay'] for r in rows]
    length = max(map(len,ids))
    model = Qwen(device,length)
    weight = model.layers[layer]['attn_output.weight']
    # Only the two relevant readout rows are required for the difference.
    model.params['output.weight']=model.params['output.weight'][[2651,366]]
    results = []
    for i in range(0,len(ids),8):
        batch = ids[i:i+8]
        seq = torch.tensor([x+[0]*(length-len(x)) for x in batch],device=device)
        pos = torch.tensor([j*length+len(x)-1 for j,x in enumerate(batch)],device=device)
        x,y = model.before(seq,layer)
        final = x.reshape(-1,W).index_select(0,pos)
        delta = final.reshape(-1,2,W).flip(1).reshape(-1,W)-final
        outcomes=[]
        for idx in [-2,-1,*range(14)]:
            if idx==-2:
                patched = y
            else:
                part=delta
                if idx>=0:
                    part=torch.zeros_like(delta)
                    part[:,idx*64:(idx+1)*64]=delta[:,idx*64:(idx+1)*64]
                updated=y.reshape(-1,W).index_add(0,pos,F.linear(part,weight))
                patched=updated.reshape_as(y)
            z=model.after(patched,layer,pos)
            outcomes.append((z[:,0]-z[:,1]).cpu().numpy())
        results.append(np.stack(outcomes))
    all_gaps=np.concatenate(results,axis=1).astype(float)
    ref=all_gaps[0]
    native = np.array([atlas['gaps'],atlas['nodes'][layer]['patch']['swapped']])
    drift = np.abs(native-all_gaps[:2])
    insist(drift.max()<.05, 'full intervention not reproduced')
    def summarize(t):
        values=(ref-t)*np.tile([1,-1],len(t)//2)
        return dict(gaps=t.tolist(),effect=float(values.mean()),
                    both=int(np.sum((values[::2]>0)&(values[1::2]>0))),
                    first=float(values[::2].mean()),second=float(values[1::2].mean()))
    heads=[summarize(t) for t in all_gaps[2:]]
    selected = (max(range(14),key=lambda j:heads[j]['effect']) if split=='dev'
                else read(HERE/'heads-dev.json')['selected'])
    doc=dict(receipt,layer=layer,split=split,device=device,program=sha(__file__),ids=[r['id'] for r in tasks],
             baseline=ref.tolist(),all_heads=summarize(all_gaps[1]),heads=heads,selected=selected,
             max_gap_drift=float(drift.max()),mean_gap_drift=float(drift.mean()))
    save(HERE/f'heads-{split}.json',doc)
    print(split,'native vs reconstructed max drift',drift.max(),'all',doc['all_heads']['effect'])
    print('chosen',selected,[(j,round(h['effect'],5),h['both']) for j,h in enumerate(heads)])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['dev','test'])
    p.add_argument('--device',choices=['cpu','mps'],default='mps')
    a=p.parse_args()
    analyze(a.split,a.device)
