"""Recreate frozen candidates from the known original and recorded indices."""
import argparse
import shutil
from pathlib import Path
import numpy as np
from gguf_debugger.reader import GGUF
from research.e2.design import sha,insist
from research.e2.lab import read
from research.ternary.study import TARGET,values,ternary,restored
HERE=Path(__file__).resolve().parent

def recover(source,destination):
    meta=read(HERE/'weights.json');insist(sha(source)==meta['source'],'wrong source')
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with GGUF(source) as model:
        target=next(t for t in model.tensors(limit=1000)['items'] if t['name']==TARGET)
        w=np.array(values(source,target));t=ternary(w)[0]
    for arm,expected in meta['artifacts'].items():
        if arm=='original':continue
        out=destination/(arm+'.gguf');insist(not out.exists(),'existing destination')
        z=t if arm=='ternary' else restored(w,t,meta['columns'][arm])
        shutil.copyfile(source,out)
        with out.open('r+b') as f:f.seek(target['file_offset']);f.write(z.tobytes())
        insist(sha(out)==expected,'reconstruction differs')
        print(arm,expected,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();recover(a.source,a.destination)
