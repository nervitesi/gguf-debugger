import sys
from .run import worker,HERE,save,read,sha,BIN
from .design import pilot

def run(backend):
 tasks=[]
 for old in pilot()[::4]:
  for style in range(2):
   a,b=old['a'],old['b']
   spec=(f'Which integer is larger, {a} or {b}? Reply only with the larger number.' if style==0 else f'Return the maximum of these two integers: {a}, {b}. Output just that integer.')
   tasks.append(dict(id=old['id']+'-numeric-'+str(style),a=a,b=b,prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+spec+'<|im_end|>\n<|im_start|>assistant\n'))
 rows=[]
 from .run import WORK
 folder=WORK/'numeric'/backend;folder.mkdir(parents=True,exist_ok=True)
 with worker(backend) as w:
  for v in tasks:
   path=folder/(v['id']+'.json')
   if not path.exists():
    r=w.free(v['prompt']);save(path,dict(task=v,text=r['text'],ended=r['eog'],generated=[f['top'] for f in r['frames']]))
   r=read(path);rows.append(r)
 dest=HERE/f'numeric-{backend}.json'
 if not dest.exists():save(dest,dict(native=sha(BIN),protocol=sha(HERE/'numeric-protocol.md'),rows=rows))
 print(backend,sum(r['ended'] and r['text'].strip()==str(max(r['task']['a'],r['task']['b'])) for r in rows),len(rows),flush=True)
if __name__=='__main__':run(sys.argv[1])
