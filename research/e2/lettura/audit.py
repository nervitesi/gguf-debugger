"""Recompute the E2 post-hoc policy, errors and paired comparisons. No model or NumPy needed."""
import argparse
import base64
import itertools
from math import fsum, isfinite
import re
import struct

from ..design import BACKENDS, END, GRIDS, HERE, cases, digest, encoded, insist, sha
from ..score import assess, compare, expected, expression, scalar
from ..verify import read
from .design import ROOT, CODES, partitions, tasks
from .policy import decide, readout, score


METHODS = ('greedy','probe','opposite','strict','inclusive')


def state(data):
    v = struct.unpack('<896f',base64.b64decode(data,validate=True))
    insist(all(map(isfinite,v)), 'invalid observation')
    return v


def frozen():
    cfg = read('lettura/frozen.json')
    p = cfg['params']
    weights = read('weights.json')
    insist(cfg['tasks']==partitions() and cfg['seal']==sha(HERE/'seal.json') and
           cfg['closure']==sha(HERE/'closure.json') and all(sha(ROOT/f)==v for f,v in cfg['files'].items()),
           'registration changed')
    insist(p['layer']==14 and p['training']==read('dev-cpu.json')['receipts'][0]
           and p['detector']==weights['detector'] and p['detector_intercept']==weights['intercept']
           and p['adapter']==weights['adapters']['trained']['sha256'], 'probe binding')
    return p


def check_fit(p, data):
    """Normal equations for original centered ridge, including the unpenalized intercept."""
    xs, residual = [], []
    w = p['coefficients']
    insist(data['frozen']==sha(ROOT/'frozen.json'), 'fit file')
    fit = [v for v in cases('fit') if v['family']=='near']
    for task, row in zip(fit,data['records'],strict=True):
        insist(row['id']==task['id'] and row['prompt']==digest(task['prompt']), 'fit row')
        x = state(row['x'])
        xs.append(x)
        residual.append((1-2*task['side'])-score(x,w,p['intercept']))
    n = len(xs)
    cols = list(zip(*xs))
    means = [fsum(col)/n for col in cols]
    penalty = .01*fsum((x-m)**2 for col,m in zip(cols,means) for x in col)/n
    err = max(abs(fsum(v*r for v,r in zip(col,residual))-penalty*c) for col,c in zip(cols,w,strict=True))
    insist(n==96 and penalty>0 and err<1e-9 and abs(fsum(residual))<1e-9, 'ridge mismatch')
    return dict(count=n,layer=p['layer'],equations=True)


def oracle():
    v = [task for task in cases('test') if task['family']=='near']
    out = {}
    for b in BACKENDS:
        rows = [r for r in read('runs/'+b+'-trained.json')['rows'] if 'near' in r['id']]
        ties, other, feasible = [], [], []
        for t,r in zip(v,rows,strict=True):
            insist(t['id']==r['id'] and r['grade']['reason'] in ('ok','wrong'), 'oracle scope')
            tree = expression(t,r['text'])
            failure = []
            for x,y in itertools.product(GRIDS,repeat=2):
                value = scalar(tree,dict(zip(t['arguments'],[x,y])))
                if type(value)!=int or value!=expected(t,x,y):
                    failure.append((x,y))
            insist(len(failure)==169-r['grade']['passed'], 'error grid')
            change = re.sub(r'<=?',lambda m:'<' if m[0]=='<=' else '<=',r['text'],count=1)
            repair = not r['grade']['ok'] and assess(t,change,r['ended'])['ok']
            insist(repair == (len(failure)==12 and all(x==-y and x!=0 for x,y in failure)),
                   'not a tie-only correction')
            if failure:
                (ties if repair else other).append(t['id'])
            feasible.append(not failure or repair)
        out[b] = dict(tie_only=ties,other=other,functions=sum(feasible),
                      pairs=sum(a and b for a,b in zip(feasible[::2],feasible[1::2])))
    return out


def evaluate_row(t, row, params, pieces, online):
    insist(row['id']==t['id'] and row['prompt']==digest(t['prompt']) and
           row['registration']==sha(ROOT/'frozen.json'), 'wrong prompt')
    ref, alt = row['greedy'],row['alternate']
    obs = iter(alt['observations'])
    found = None
    for step, token in enumerate(ref['generated']):
        if step==0 or token not in CODES:
            continue
        x = next(obs,None)
        insist(x is not None and x['step']==step, 'missing observation')
        g,s = readout(state(x['state']),params)
        insist(abs(g-x['gate'])<1e-12 and abs(s-x['rule'])<1e-12, 'different score')
        decision = decide(step,token,g,s)
        if decision:
            found = dict(step=step,**decision)
            break
    insist(next(obs,None) is None and found==alt['selected'], 'first eligible decision')
    winners = alt['winners']
    ids = list(winners)
    if found:
        i = found['step']
        insist(ref['generated'][:i+1]==ids[:i+1], 'different shared prefix')
        ids[i] = found['flip']
    else:
        insist(ref['generated']==winners, 'unexpected change without trigger')
    insist(alt['generated']==ids, 'extra forced token')
    for path in (ref,alt):
        tokens = path['generated']
        insist(0<len(tokens)<=64 and END not in tokens[:-1] and (tokens[-1]==END)==path['ended']
               and (path['ended'] or len(tokens)==64), 'invalid stop')
        value = b''.join(pieces[i] for i in tokens if i!=END).decode('utf8','replace')
        insist(value==path['text'], 'token text')
    values = {}
    for method in METHODS:
        change = bool(found and found[method]!=found['greedy'])
        path = alt if change else ref
        values[method] = dict(id=t['id'],grade=assess(t,path['text'],path['ended']),changed=change,
                              fired=bool(found),tokens=path['generated'])
    insist(('online' in row)==online, 'online coverage')
    if online:
        insist(values['probe']['tokens']==row['online']['generated'], 'live decision mismatch')
    return values


def section_summary(data, section):
    subgroup = [(t,d) for t,d in data if t['section']==section]
    ts = [dict(t,family=section) for t,_ in subgroup]
    arms = {k:[d[k] for _,d in subgroup] for k in METHODS}
    output = dict(n=len(ts),activated=sum(r['fired'] for r in arms['probe']),arms={})
    for k,rows in arms.items():
        valid = [r['grade']['ok'] for r in rows]
        metrics = dict(ok=sum(valid),changed=sum(r['changed'] for r in rows))
        if section!='guard':
            insist(all(x['pair']==y['pair'] and x['side']==0 and y['side']==1
                       for x,y in zip(ts[::2],ts[1::2],strict=True)), 'incomplete pair')
            metrics['pairs'] = sum(a and b for a,b in zip(valid[::2],valid[1::2],strict=True))
        output['arms'][k] = metrics
    # E2's paired test looks up its second response by the "-second" suffix.
    # Use the same keys for the new -0/-1 IDs only during this paired reduction.
    def key(t):
        return t['id'] if section=='guard' else t['pair']+('-first' if t['side']==0 else '-second')
    normalized = [dict(t,id=key(t)) for t in ts]
    def normalized_rows(k):
        return [dict(row,id=key(t)) for t,row in zip(ts,arms[k],strict=True)]
    for k in ('greedy','opposite'):
        paired = compare(normalized,normalized_rows('probe'),normalized_rows(k),section)
        field = 'ok' if section=='guard' else 'pairs'
        insist(sum(paired['group_deltas'])==output['arms']['probe'][field]-output['arms'][k][field],
               'inconsistent paired results')
        output['vs_'+k] = paired
    for result in ('gained','lost'):
        output[result] = [t['id'] for t,d in subgroup if d['probe']['grade']['ok']==(result=='gained')
                          and d['probe']['grade']['ok']!=d['greedy']['grade']['ok']]
    return output


def evaluate(split, backend, params):
    doc = read('lettura/'+split+'-'+backend+'.json')
    insist(doc['split']==split and doc['backend']==backend and doc['frozen']==sha(ROOT/'frozen.json')
           and doc['source']==sha(ROOT/'live.py') and doc['device']==dict(adapter=True,mode='plain',
           device='CPU' if backend=='cpu' else 'MTL0'), 'wrong run')
    pieces = {int(k):bytes.fromhex(v) for k,v in doc['pieces'].items()}
    insist(all(pieces[k]==v for k,v in CODES.items()) and pieces[END]==b'<|im_end|>', 'token dictionary')
    if split=='old':
        old = read('runs/'+backend+'-trained.json')['rows']
        insist([r['original'] for r in doc['rows']]==[r['generated'] for r in old], 'old baseline')
    data = [(t, evaluate_row(t,row,params,pieces,split=='new' and i<10))
            for i,(t,row) in enumerate(zip(tasks(split),doc['rows'],strict=True))]
    report = {k:section_summary(data,k) for k in sorted({t['section'] for t,_ in data})}
    report['chunk_differences'] = [r['id'] for r in doc['rows'] if r['original']!=r['greedy']['generated']]
    return report,data


def diagnostics(backend):
    """Descriptive checks after opening these results. Never used to select a threshold."""
    doc = read('lettura/new-'+backend+'.json')
    groups = {}
    for kind in ('name','ordinal','far','reverse'):
        paired = [(t,row) for t,row in zip(tasks('new'),doc['rows'],strict=True) if t['variant']==kind]
        insist(len(paired)==24 and all(r['alternate']['selected'] for _,r in paired),'unobserved fork')
        scores = [r['alternate']['observations'][-1]['rule'] for _,r in paired]
        groups[kind] = dict(positive=sum(s>0 for s in scores),
            first_above_second=sum(a>b for a,b in zip(scores[::2],scores[1::2])),
            classified=sum((s>0 if v['side']==0 else s<0) for s,(v,_) in zip(scores,paired)),
            first_mean=fsum(scores[::2])/12,second_mean=fsum(scores[1::2])/12)
        if kind=='reverse':
            both_reversed = 0
            for t,r in paired:
                a,b = t['arguments']
                wrong = {f' abs({a}) {op} abs({b}) else {a}' for op in ('<','<=')}
                both_reversed += t['prefix'].endswith(f'return {b} if') and (
                    {r['greedy']['text'],r['alternate']['text']}==wrong)
            groups[kind]['wrong_direction_both_branches'] = both_reversed
    return groups


def audit():
    p = frozen()
    root = dict(registration=sha(ROOT/'frozen.json'),oracle=oracle(),fit=check_fit(p,read('lettura/fit-x.json')))
    for split in ('old','new'):
        out, data = {}, {}
        for backend in BACKENDS:
            out[backend],data[backend] = evaluate(split,backend,p)
            if split=='new':
                out[backend]['diagnostics'] = diagnostics(backend)
        out['device_differences'] = {k:[t['id'] for (t,a),(_,b) in zip(data['cpu'],data['metal'],strict=True)
                                        if a[k]['tokens']!=b[k]['tokens']] for k in METHODS}
        root[split] = out
    root['files'] = {f.name:sha(f) for f in ROOT.iterdir() if f.suffix in ('.json','.py') and f.name!='report.json'}
    return root


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--record',action='store_true')
    r = audit()
    if a.parse_args().record:
        with (ROOT/'report.json').open('xb') as f:
            f.write(encoded(r)+b'\n')
    else:
        insist(r==read('lettura/report.json'),'changed report')
    print('E2 readout OK',sha(ROOT/'report.json'))
    for split in ('old','new'):
        for b in BACKENDS:
            print(split,b,{k:[s['arms'][a].get('pairs',s['arms'][a]['ok']) for a in METHODS]
                           for k,s in r[split][b].items() if 'arms' in s})
