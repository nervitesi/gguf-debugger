"""Post-E2 symmetry control. Only private, temporary derived files are written."""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from gguf_debugger.reader import GGUF
from .adapter import export, string
from .design import BACKENDS, HERE, MODEL, cases, insist, sha
from .lab import BASE, LAB, V, W, Worker, preflight, save
from .trace import NATIVE


def copy_model(dest,mode):
    insist(mode in ('readout','ones','f32'),'operation')
    with GGUF(BASE) as model, BASE.open('rb') as src, dest.open('xb') as f:
        ts=model.tensors(limit=1000)['items']
        insist(len(ts)==291==model.tensor_count,'tensor list')
        if mode!='f32':
            shutil.copyfileobj(src,f,1024**2)
        else:
            header=bytearray(src.read(model.metadata_end))
            kind,i,j=model.metadata_value_ranges()['general.file_type']
            insist(kind==4 and j-i==4,'file type')
            struct.pack_into('<I',header,i,0)
            f.write(header)
            offset=0
            for t in ts:
                shape=t['dimensions']
                f.write(string(t['name']) + struct.pack('<I',len(shape)))
                f.write(struct.pack('<'+'Q'*len(shape)+'IQ',*shape,0,offset))
                t['type']='F32'
                t['offset']=offset
                offset += t['n_elements']*4
                offset += -offset%model.alignment
            f.write(bytes(-f.tell()%model.alignment))
            base=f.tell()
            for t in ts:
                t['file_offset']=base+t['offset']
        count=0
        for t in ts:
            if mode=='readout' and t['name']!='output.weight':
                continue
            word={'F16':b'\x00\x3c','F32':b'\x00\x00\x80\x3f'}[t['type']]
            n=t['n_elements']
            f.seek(t['file_offset'])
            while n:
                m=min(1024**2,n)
                f.write(word*m)
                n-=m
                count+=m
    with GGUF(dest) as f:
        insist(f.validate()['complete'],'invalid temporary copy')
        for t in f.tensors(limit=1000)['items']:
            if mode=='readout' and t['name']!='output.weight':
                continue
            values=np.memmap(dest,dtype='<f4' if t['type']=='F32' else '<f2',mode='r',
                             offset=t['file_offset'],shape=(t['n_elements'],))
            insist(bool(np.all(values==1)), 'incomplete write')
            del values
    return dict(count=count,sha256=sha(dest),bytes=dest.stat().st_size)


def diagnostic(folder,backend,model,v):
    dst=folder/(backend+'-failure.jsonl')
    cmd=[NATIVE,'--model',model,'--prompt',v['prompt'],'--n-predict','0','--gpu-layers',
         '99' if backend=='metal' else '0','--filter','ffn_silu','--filter','ffn_out-',
         '--filter','ffn_inp-','--filter','result_norm','--filter','l_out-',
         '--output',dst,'--max-tensor-bytes','2097152','--max-events','1024','--samples','0']
    proc=subprocess.run(cmd,capture_output=True,timeout=120)
    out=dict(exit_code=proc.returncode)
    if dst.exists():
        for line in dst.read_bytes().splitlines():
            row=json.loads(line)
            if row.get('event')=='tensor':
                stats=row.get('sample_stats',{})
                if stats.get('nan_count',0) or stats.get('infinity_count',0):
                    out.update(first_observed=row['name'],stats=stats)
                    break
    return out


def measure(model,adapter,backend,tasks,folder,mode):
    rows=[]
    try:
        with Worker(backend,model=model,adapter=adapter) as runner:
            for v in tasks:
                text=v.get('left',v['ref'])
                r,data=runner.send(prompt=v['prompt'],replay=text,logits=True)
                z=data.reshape(-1,V)
                a=z[-1]
                lse=np.log(np.exp(a.astype(float)-float(a.max())).sum())
                rows.append(dict(id=v['id'],steps=len(z),winners=z.argmax(1).tolist(),
                                 spans=np.ptp(z,axis=1).astype(float).tolist(),distinct_last=len(np.unique(a)),
                                 top_probability_last=float(np.exp(-lse)),last_range=[float(a.min()),float(a.max())]))
            return dict(device=runner.info['device'],finite=True,rows=rows)
    except RuntimeError as err:
        if mode not in ('ones','f32') or 'bad logits' not in str(err):
            raise
        return dict(finite=False,reason='nonfinite logits',completed=rows,
                    diagnostic=diagnostic(folder,backend,model,tasks[len(rows)]))


def trial():
    header=preflight()
    tasks=cases('fit')[:2]+[cases('fit')[-16]]
    runs={}
    for mode in ('base','lora_ones','readout','ones','f32'):
        with tempfile.TemporaryDirectory(dir=LAB,prefix='symmetry-') as name:
            folder=Path(name)
            model,adapter=BASE,None
            info={}
            if mode=='lora_ones':
                adapter=folder/'uniform.gguf'
                info=dict(count=4*W,sha256=export(adapter,14,[1.]*(2*W),[1.]*(2*W)))
            elif mode!='base':
                model=folder/(mode+'.gguf')
                info=copy_model(model,mode)
            for backend in BACKENDS:
                item=measure(model,adapter,backend,tasks,folder,mode)
                info[backend]=item
                print(mode,backend,item.get('diagnostic') or
                      [(r['distinct_last'],r['winners'][-1],round(r['spans'][-1],4)) for r in item['rows']],
                      flush=True)
            runs[mode]=info
    insist(sha(BASE)==MODEL,'original model changed')
    save(HERE/'ones.json',dict(header,program=sha(__file__),vocabulary=V,runs=runs))


if __name__ == '__main__':
    trial()
