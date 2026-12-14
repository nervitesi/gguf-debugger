"""Reconstruct live decisions and compare semantics without running generated code."""
import itertools
import json
from pathlib import Path
from research.e1.score import expression, scalar
from research.e2.design import GRIDS, ORIGINAL, digest, insist, sha
from research.e2.score import assess, expected
from research.firstdivergence.design import cases
from .policy import ARMS, decide

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def check(v, row, arm):
    text = ''
    events = row['events']
    insist(row['id']==v['id'] and 1<=len(events)<=64, 'coverage')
    for i, event in enumerate(events):
        if event['end']:
            reason = 'eog'
            break
        cmd = decide(arm,v['prompt'],text,event['piece'])
        insist(cmd==event['command'] and ('replace' in cmd)==('replacement' in event),'decision')
        if 'stop' in cmd:
            text = (text+event['piece'])[:cmd['cut']]
            reason = 'external'
            break
        if 'replace' in cmd:
            change = event['replacement']
            insist(change['piece'] and cmd['replace'].startswith(change['piece']) and
                   change['score']<=event['max'], 'replacement')
        text += event.get('replacement',event)['piece']
    else:
        reason = 'limit'
        insist(len(events)==64,'early truncation')
    insist(i==len(events)-1 and reason==row['reason'] and text==row['text'],'reconstruction')
    insist(assess(v,text,reason!='limit')==row['grade'],'grade')
    if row['grade']['reason'] in ('syntax','extra_code','unsupported'):
        return None
    node = expression(v,text)
    passed = set()
    for a,b in itertools.product(GRIDS,repeat=2):
        result = scalar(node,dict(zip(v['arguments'],(a,b))))
        target = expected(v,a,b)
        if type(result)==type(target) and result==target:
            passed.add((a,b))
    insist(len(passed)==row['grade']['passed'],'input scores')
    return passed


def summary(group,backend):
    tasks = cases('test') if group=='known' else read(HERE/'fresh.json')
    result, correct, valid, complete = {}, {}, {}, {}
    archive = read(HERE.parent/'firstdivergence'/f'{backend}.json')['rows']
    for arm in ARMS:
        data = read(HERE/f'{group}-{backend}-{arm}.json')
        h,rows = data['header'],data['rows']
        insist(h['source']==ORIGINAL and h['backend']==backend and h['tasks']==digest(read(HERE/'fresh.json'))
               and data['arm']==arm and data['group']==group and len(rows)==len(tasks)==24,'binding')
        insist(all(sha(HERE/k)==s for k,s in h['files'].items()),'protocol')
        valid[arm] = [check(v,r,arm) for v,r in zip(tasks,rows)]
        if group=='known' and arm=='base':
            insist(all([e['top'] for e in r['events']]==old['generated'] for r,old in zip(rows,archive)),'archive')
        if arm=='base':
            base = rows
        else:
            for r,old in zip(rows,base):
                if 'guard' in r['id']:
                    insist(r==old,'control changed')
                for event,ref in zip(r['events'],old['events']):
                    insist(event['top']==ref['top'] and event['max']==ref['max'],'common prefix')
                    if event.get('command'):
                        break
        ok = correct[arm] = {r['id'] for r in rows if r['grade']['ok']}
        pairs = complete[arm] = {v['pair'] for v in tasks if 'pair' in v and
                                 all(v['pair']+'-'+str(i) in ok for i in (0,1))}
        info = dict(correct=len(ok),pairs=sorted(pairs),controls=sum(v['family']=='guard' and v['id'] in ok for v in tasks),
                    external=sum(r['reason']=='external' for r in rows),eog=sum(r['reason']=='eog' for r in rows),
                    steps=sum(len(r['events']) for r in rows),
                    edits=sum('replacement' in e for r in rows for e in r['events']))
        for ref in ('base','stop'):
            if ref not in correct:continue
            both = [(a,b) for a,b in zip(valid[ref],valid[arm]) if a is not None and b is not None]
            info[ref] = dict(gains=sorted(ok-correct[ref]), losses=sorted(correct[ref]-ok),
                             comparable=len(both),inputs_lost=sum(len(a-b) for a,b in both),
                             inputs_gained=sum(len(b-a) for a,b in both))
        if arm!='base':
            ref = 'base' if arm=='stop' else 'stop'
            gain = len(pairs)>len(complete[ref]) if arm=='both' else len(ok)>len(correct[ref])
            info['success'] = gain and info['controls']==8 and correct[ref]<=ok and correct['base']<=ok
        result[arm] = info
    return result


def audit():
    out = {}
    for group in ('known','fresh'):
        doc = {b:summary(group,b) for b in ('cpu','metal')}
        doc['different'] = {}
        for arm in ARMS:
            cpu,metal = [read(HERE/f'{group}-{b}-{arm}.json')['rows'] for b in ('cpu','metal')]
            def seq(r):
                return r['text'],r['reason'],[(e['top'],e.get('replacement',{}).get('chosen')) for e in r['events']]
            doc['different'][arm] = [a['id'] for a,b in zip(cpu,metal) if seq(a)!=seq(b)]
        out[group] = doc
    return out


if __name__=='__main__':
    for name,value in read(HERE/'manifest.json').items():
        insist(sha(HERE/name)==value,'altered '+name)
    insist(audit()==read(HERE/'audit.json'),'audit differs')
    print('Verified decisions, outputs, semantic transitions and backend comparisons')
