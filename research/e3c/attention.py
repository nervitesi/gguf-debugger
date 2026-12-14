"""Capture source attention probabilities and rank final-query symbol readers."""
import sys,subprocess,json
from pathlib import Path
import numpy as np
from research.e2.lab import ROOT,CLEAN,read,save
from research.e2.design import sha,insist
from .design import cases
HERE=Path(__file__).resolve().parent
WORK=ROOT/'traces/e3c'
TRACE=ROOT/'build/bin/gguf-trace'
def collect(split,backend):
 rows=[]
 with_source=read(HERE.parent/'e3b/copy/models.json')['input_ids']
 for v in cases(split):
  folder=WORK/'attention'/split/backend;folder.mkdir(parents=True,exist_ok=True)
  path=folder/(v['id']+'.jsonl');receipt=path.with_suffix('.receipt')
  args=[TRACE,'--model',CLEAN,'--prompt',v['prompt'],'--n-predict','0','--gpu-layers','99' if backend=='metal' else '0','--threads','4','--output',path,'--filter','kq_soft_max-','--max-events','64','--max-tensor-bytes','4194304','--max-total-bytes','67108864','--samples','0','--save-tensor-data','--compare-prefill-logits']
  if not receipt.exists():
   p=subprocess.run(args,capture_output=True,timeout=180);insist(p.returncode==0,p.stderr[-800:].decode(errors='replace'))
   save(receipt,dict(protocol=sha(HERE/'protocol.md'),program=sha(__file__),trace=sha(TRACE),events=sha(path),data=sha(Path(str(path)+'.data.bin'))))
  r=read(receipt);insist(r['events']==sha(path) and r['data']==sha(Path(str(path)+'.data.bin')),'trace hash')
  events=[json.loads(line) for line in path.read_text().splitlines()];insist(events[-1]['status']=='completed','incomplete')
  tokens=events[0]['prompt_token_ids'];symbol=with_source[ord(v['a'])-65][0];positions=[i for i,t in enumerate(tokens) if t==symbol];insist(len(positions)==1,'ambiguous symbol token')
  pos=positions[0];scores=np.zeros((24,14));peaks=np.zeros((24,14),int);seen=set()
  payload=Path(str(path)+'.data.bin').read_bytes()
  for e in events:
   if e['event']!='tensor' or not e['name'].startswith('kq_soft_max-'):continue
   layer=int(e['name'].split('-')[-1]);shape=e['shape'];insist(e['dtype']=='f32' and not e['capture_partial'],'attention payload')
   block=np.frombuffer(payload,'<f4',int(np.prod(shape)),e['data_offset_bytes']).reshape(shape[::-1])
   matrix=block.reshape(-1,shape[1],shape[0])[:,-1,:len(tokens)]
   insist(matrix.shape==(14,len(tokens)) and np.isfinite(matrix).all() and np.max(np.abs(matrix.sum(1)-1))<1e-4,'attention shape/sums')
   scores[layer]=matrix[:,pos];peaks[layer]=matrix.argmax(1);seen.add(layer)
  insist(len(seen)==24,'missing layers')
  compare=[e for e in events if e['event']=='prefill_logits_comparison'];insist(len(compare)==1,'missing trace control')
  rows.append(dict(id=v['id'],tokens=tokens,symbol_position=pos,mass=scores.tolist(),peaks=peaks.tolist(),comparison=compare[0],receipt=sha(receipt)))
  print('attention',split,backend,v['id'],flush=True)
 dest=HERE/f'attention-{split}-{backend}.json'
 if not dest.exists():save(dest,dict(protocol=sha(HERE/'protocol.md'),rows=rows))
if __name__=='__main__':collect(*sys.argv[1:])
