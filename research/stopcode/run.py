"""Run live decoding. The scorer sees the result only after decoding ends."""
import sys
from pathlib import Path
from research.e2.design import ORIGINAL, encoded, insist, sha, digest
from research.e2.lab import ROOT, CLEAN, Worker, save, read
from research.e2.score import assess
from research.firstdivergence.design import cases
from .policy import ARMS, decide

HERE = Path(__file__).resolve().parent
WORK = ROOT/'traces/stopcode'
BIN = ROOT/'build/bin/gguf-stopcode'


def generate(worker, prompt, arm):
    def send(data):
        worker.p.stdin.write(encoded(data)+b'\n')
        worker.p.stdin.flush()
    send(dict(prompt=prompt))
    events, text, reason = [], '', 'limit'
    for _ in range(64):
        event = worker._line()
        events.append(event)
        if event['end']:
            reason = 'eog'
            break
        cmd = decide(arm, prompt, text, event['piece'])
        event['command'] = cmd
        send(cmd)
        if 'stop' in cmd:
            text = (text+event['piece'])[:cmd['cut']]
            reason = 'external'
            break
        if 'replace' in cmd:
            event['replacement'] = worker._line()
        text += event.get('replacement', event)['piece']
    return dict(text=text, reason=reason, events=events)


def run(backend):
    tasks = read(HERE/'fresh.json')
    insist(sha(CLEAN)==ORIGINAL,'original')
    header = dict(source=ORIGINAL, native=sha(BIN), backend=backend, tasks=digest(tasks),
                  files={f:sha(HERE/f) for f in ('policy.py','protocol.md','run.py')})
    old = read(HERE.parent/'firstdivergence'/f'{backend}.json')['rows']
    archive = cases('test')
    worker = Worker(backend,model=CLEAN)
    worker.cmd[0] = BIN
    folder = WORK/backend
    folder.mkdir(exist_ok=True,parents=True)
    if not (folder/'header.json').exists():
        save(folder/'header.json',header)
    insist(header==read(folder/'header.json'),'cache binding')
    with worker as w:
        for group, items in [('known',archive),('fresh',tasks)]:
            for arm in ARMS:
                rows = []
                for i,v in enumerate(items):
                    f = folder/f"{group}-{arm}-{i}.json"
                    if not f.exists():
                        row = generate(w,v['prompt'],arm)
                        row['id'] = v['id']
                        row['grade'] = assess(v,row['text'],row['reason']!='limit')
                        save(f,row)
                    row = read(f)
                    insist(row['id']==v['id'] and row['grade']==assess(v,row['text'],row['reason']!='limit'),'grade')
                    if group=='known' and arm=='base':
                        insist([x['top'] for x in row['events']]==old[i]['generated'] and row['text']==old[i]['text'],'baseline drift')
                    rows.append(row)
                out = dict(header=header,group=group,arm=arm,device=w.info,rows=rows)
                dest = HERE/f'{group}-{backend}-{arm}.json'
                if not dest.exists():
                    save(dest,out)
                insist(out==read(dest),'changed report')
                print(backend,group,arm,sum(x['grade']['ok'] for x in rows),flush=True)

if __name__=='__main__':
    run(sys.argv[1])
