"""Independent gguf-trace replay with callback on/off for two development requests."""
import json
import subprocess
import tempfile
from pathlib import Path
from research.e2.lab import CLEAN, LAB, read, save
from research.e2.design import cases, insist, sha
from research.e2.trace import NATIVE
from .study import HERE, WORK, ARMS

def run():
    output={}
    for b in ('cpu','metal'):
        output[b]={}
        for a in ARMS:
            model=CLEAN if a=='original' else WORK/(a+'.gguf')
            results=[]
            for v in cases('dev')[:2]:
                with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                    dest=Path(tmp)/'trace.jsonl'
                    command=[NATIVE,'--model',model,'--prompt',v['prompt'],'--replay-text',v['ref'],
                        '--gpu-layers','99' if b=='metal' else '0','--threads','4','--output',dest,
                        '--filter','kqv_out-14','--max-events','64','--max-tensor-bytes','4096','--samples','0']
                    p=subprocess.run(command,capture_output=True,timeout=120)
                    insist(p.returncode==0,p.stderr[-500:].decode(errors='replace'))
                    events=[json.loads(line) for line in dest.read_bytes().splitlines()]
                    comparisons=[e for e in events if e['event'] in ('prefill_logits_comparison','decode_logits_comparison')]
                    insist(events[-1]['status']=='completed' and len(comparisons)>1,'incomplete tracing')
                    results.append(dict(id=v['id'],rows=len(comparisons),
                        max_error=max(c['max_absolute_difference'] for c in comparisons),
                        top_changes=sum(c['baseline_argmax_token_id']!=c['observed_argmax_token_id'] for c in comparisons)))
            output[b][a]=results
            print(b,a,results,flush=True)
    save(HERE/'tracing.json',dict(native=sha(NATIVE),weights=sha(HERE/'weights.json'),results=output))

if __name__=='__main__':run()
