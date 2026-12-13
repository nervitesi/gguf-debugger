"""Recreate candidates from the original GGUF and the registered column indices."""
import argparse
from pathlib import Path
import shutil
import numpy as np
from gguf_debugger.reader import GGUF
from research.e2.design import ORIGINAL, insist, sha
from .study import TARGET, ARMS, ternary, values, restored
from .audit import read

def recover(source,output):
    source,output=Path(source),Path(output)
    book=read('weights.json')
    insist(sha(source)==ORIGINAL,'different original')
    output.mkdir(parents=True,exist_ok=True)
    with GGUF(source) as model:
        matrices=[p for p in model.tensors(limit=1000)['items']
                  if p['name'].startswith('blk.') and len(p['dimensions'])==2]
        for arm in ARMS[1:]:
            path=output/(arm+'.gguf')
            insist(not path.exists(),'output already exists')
            shutil.copyfile(source,path)
            with path.open('r+b') as out:
                for t in matrices if arm=='global' else [p for p in matrices if p['name']==TARGET]:
                    w=values(source,t)
                    z=ternary(w)[0]
                    if arm in ('selected','random'):z=restored(w,z,book['columns' if arm=='selected' else 'random'])
                    out.seek(t['file_offset']);out.write(z.tobytes())
            insist(sha(path)==book['artifacts'][arm],'different export')
            print(arm,sha(path),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('output')
    a=p.parse_args()
    recover(a.source,a.output)
