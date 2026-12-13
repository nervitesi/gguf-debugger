"""Portable E2 audit. Reads the published tokens and measurements, never calls a model."""
import hashlib
import json
import math
from statistics import mean

from .adapter import gguf
from .design import (HERE, END, METHODS, ARMS, BACKENDS, MODEL, ORIGINAL, cases, digest, encoded,
                     example, insist, registered, sha)
from .score import assess, compare, selection, totals


def read(name):
    return json.loads((HERE/name).read_bytes())


def close(a,b):
    insist(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10), 'inconsistent numeric reduction')


def check_catalog():
    registration=registered()
    seal=read('seal.json')
    insist(seal['design']==registration, 'seal or design')
    for f,checksum in seal['files'].items():
        insist(sha(HERE/f)==checksum, 'frozen source '+f)
    dev=read('development.json')
    for method in METHODS:
        best=max((f'{method}-{i}' for i in range(3)),key=lambda a:selection(dev['arms'][a]['summary']))
        insist(best==dev['chosen'][method], 'wrong checkpoint')
    main=read('weights.json')
    inv=read('inverse-weights.json')
    insist(main['layer']==inv['layer']==read('dev-cpu.json')['layer']==14,'wrong projection')
    all_parts=main['adapters']|inv['adapters']
    insist(set(all_parts)=={'direct','trained','direct_placebo','trained_placebo','inverse','negative'},'adapters')
    for name,row in all_parts.items():
        key=hashlib.sha256(gguf(14,row['a'],row['b'])).hexdigest()
        insist(key==row['sha256'],'GGUF '+name)
        if name in main['adapters']:
            insist(key==seal['artifacts'][name+'.gguf'],'published weights')
    for method in METHODS:
        r=main['adapters'][method]
        insist(r['sha256']==read(method+'-fit.json')['candidates'][dev['chosen'][method]]['sha256'],'fit binding')
        placebo=main['adapters'][method+'_placebo']
        insist(r['a']==placebo['a'],'wrong placebo input')
        for k,l in [(0,0),(0,1),(1,1)]:
            def gram(m):
                return math.fsum(m['b'][i+k]*m['b'][i+l] for i in range(0,1792,2))
            close(gram(r),gram(placebo))
        gate={k:main[k] for k in ('layer','detector','intercept')} | dict(a=r['a'],b=r['b'])
        insist(hashlib.sha256(encoded(gate)+b'\n').hexdigest()==seal['artifacts'][method+'_gate.json'],'detector')
    trained=main['adapters']['trained']
    undo=inv['adapters']['negative']
    insist(trained['a']==undo['a'] and trained['b']==[-v for v in undo['b']], 'opposite adapter')
    inverse=inv['adapters']['inverse']
    report=read('inverse-fit.json')
    insist(inverse['sha256']==report['output_sha256'] and trained['sha256']==report['reference_sha256'],
           'inverse report')
    def matrix(row):
        a,b=row['a'],row['b']
        for j in range(0,len(b),2):
            for i in range(896):
                yield a[i]*b[j]+a[896+i]*b[j+1]
    error=math.sqrt(math.fsum((x-y)**2 for x,y in zip(matrix(trained),matrix(inverse)))/
                    math.fsum(x*x for x in matrix(trained)))
    close(error,report['relative_product_error'])
    return seal


def check_row(v,r,pieces,gate):
    def decode(ids):
        return b''.join(pieces[x] for x in ids).decode('utf8','replace')
    ids=r['generated']
    insist(v['id']==r['id'] and 0<len(ids)<=64 and END not in ids[:-1] and
           (ids[-1]==END)==r['ended'] and (r['ended'] or len(ids)==64),'free token interval')
    body=decode(ids[:-1] if r['ended'] else ids)
    insist(body==r['text'] and r['grade']==assess(v,body,r['ended']),'free text and grade '+v['id'])
    insist(r['exact']==(body==v['ref'] and r['ended']),'strict reference')
    insist(len(r['gate'])==(len(ids)-1 if gate else 0) and all(map(math.isfinite,r['gate'])),'gate')
    if v['family']=='guard':
        insist('forced' not in r,'guard prompt')
        return
    left,forced,ops=r['left'],r['forced'],r['operators']
    insist(decode(left)==v['left'] and decode([ops[v['side']]])==v['op'] and
           len(forced)==len(left)+1 and len(ops)==2 and len(set(ops))==2,'fork')
    insist(len(r['fixed_gate'])==(len(left) if gate else 0),'fixed gate')
    for i,token in enumerate(forced):
        if i>=len(ids) or ids[:i]!=left[:i]:
            break
        insist(ids[i]==token, 'unsynchronized shared steps')
    insist((left==ids[:len(left)])==r['prefix'] and (forced[-1]==ops[v['side']])==r['correct'],'operator')
    close(r['gap'],r['le']-r['lt'])
    if forced[-1] in ops:
        insist(r['gap']*(1-2*ops.index(forced[-1]))>=0, 'contradictory operator sign')


def validate_runs(seal):
    backend=read('backend.json')
    pieces={int(k):bytes.fromhex(v) for k,v in backend['pieces'].items()}
    insist(pieces[END]==b'<|im_end|>','end marker')
    key=sha(HERE/'seal.json')
    insist(backend['seal']==key,'wrong backend analysis')
    tasks=cases('test')
    results={}
    for b in BACKENDS:
        summary=read(f'summary-{b}.json')
        insist(summary['sealed']==key and set(summary['arms'])==set(ARMS),'incomplete arms')
        results[b]={}
        for a in ARMS:
            file=f'runs/{b}-{a}.json'
            r=read(file)
            expected=tasks if a!='example' else [dict(v,prompt=example(v)) for v in tasks if v['family']!='guard']
            gate=a.endswith('_gate')
            adapter=seal['artifacts'].get(a+('.json' if gate else '.gguf'))
            insist(r['arm']==a and r['backend']==b and r['split']=='test' and r['tasks']==digest(expected) and
                   r['sealed']==key and r['design']==seal['design'] and r['evaluator']==sha(HERE/'evaluate.py') and
                   r['native_sha256']==seal['native_sha256'] and r['adapter']==adapter and
                   r['model']==(ORIGINAL if a=='original' else MODEL),'model or partition')
            insist(r['device']==dict(adapter=bool(adapter and not gate),device='CPU' if b=='cpu' else 'MTL0',
                                     mode='gate' if gate else 'plain'),'backend')
            for v,row in zip(expected,r['rows'],strict=True):
                check_row(v,row,pieces,gate)
            recalc=totals(expected,r['rows'])
            insist(recalc==r['summary'] and summary['arms'][a]==dict(sha256=sha(HERE/file),summary=recalc),'summary')
            results[b][a]=r['rows']
    forced_frames=changed=different_text=free_n=0
    worst=0.
    distances={}
    for a in ARMS:
        series=iter(backend['arms'][a])
        mismatches=[]
        for x,y in zip(results['cpu'][a],results['metal'][a],strict=True):
            insist(x['id']==y['id'],'sample pairing')
            free_n+=1
            if x['generated']!=y['generated']:
                mismatches.append(x['id'])
            if 'forced' not in x:
                continue
            r=next(series)
            insist(x['id']==r['id'] and x['left']==y['left'] and x['operators']==y['operators'],'forced pairing')
            n=len(x['forced'])
            count=sum(p!=q for p,q in zip(x['forced'],y['forced'],strict=True))
            insist(len(r['maxima'])==len(r['squared'])==n and count==r['winners'],'maxima')
            insist(all(m>=0 and m*m<=s+1e-9 and s<=151936*m*m+1e-9 for m,s in zip(r['maxima'],r['squared'])),
                   'logit bounds')
            insist(r['maxima'][-1]>=max(abs(x[k]-y[k]) for k in ['le','lt']), 'fork difference')
            worst=max(worst,max(r['maxima']))
            forced_frames+=n
            changed+=count
        insist(next(series,None) is None,'unregistered replays')
        distances[a]=mismatches
        different_text+=len(mismatches)
    return results,dict(free_n=free_n,different=different_text,free_differences=distances,
                        forced_frames=forced_frames,changed=changed,peak=worst,
                        logit_pairs=forced_frames*151936)


def check_sites(key):
    r=read(key+'.json')
    tasks=[v for v in cases(key.split('-')[0]) if v['family']=='near']
    n=len(tasks)
    insist(r['ids']==[v['id'] for v in tasks] and r['gaps']==r['sham'] and
           len(r['nodes'])==48 and r['layer']==14,'site scope')
    for idx,node in enumerate(r['nodes']):
        insist(node['site']==('kqv_out' if idx<24 else 'l_out') and node['layer']==idx%24,'node')
        for where in ('start','fork'):
            a=node[where]
            vals=a['scores']
            insist(len(vals)==n,'probe count')
            close(a['order'],mean(1 if v>w else .5 if w==v else 0 for v,w in zip(vals[::2],vals[1::2])))
            close(a['accuracy'],mean(.5 if v==0 else int(v*(1-2*(i%2))>0) for i,v in enumerate(vals)))
        patch=node['patch']
        def gain(k):
            return [(1-2*(i%2))*(v-w) for i,(v,w) in enumerate(zip(r['gaps'],patch[k],strict=True))]
        delta=gain('swapped')
        placebo=gain('noise')
        close(mean(delta),patch['toward'])
        close(mean(placebo),patch['random'])
        close(mean(delta)-mean(placebo),patch['effect'])
        close(mean(delta[::2]),patch['first'])
        close(mean(delta[1::2]),patch['second'])
        insist(sum(x>0 and y>0 for x,y in zip(delta[::2],delta[1::2]))==patch['both'],'direction')
        insist(sum(x*y<0 for x,y in zip(r['gaps'],patch['swapped']))==patch['changed_sign'],'changed signs')
        if idx==47:
            insist(max(abs(x-r['gaps'][i^1]) for i,x in enumerate(patch['swapped']))<2e-5,'residual donor')
    if key=='dev-cpu':
        eligible=[i for i in range(24) if r['nodes'][i]['fork']['order']>=.75]
        insist(eligible and max(eligible,key=lambda i:r['nodes'][i]['patch']['effect'])==14,'site selection')
    return r


def reverse_check(key):
    for b in BACKENDS:
        r=read(f'inverse-{b}.json')
        insist([x['id'] for x in r['rows']]==[v['id'] for v in cases('dev')],'inverse set')
        insist(r['inverse']==read('inverse-fit.json')['output_sha256'] and r['seal']==key,'inverse binding')
        s=r['summary']
        insist(s['same_tokens']==sum(x['trained']==x['inverse'] for x in r['rows']) and
               s['total']==sum(x['n'] for x in r['rows']) and
               s['changed']==sum(x['changed'] for x in r['rows']),'inverse results')
        close(max(x['maximum'] for x in r['rows']),s['max_error'])
        close(math.sqrt(sum(x['squared'] for x in r['rows'])/(s['total']*151936)),s['rms'])
    doc=read('paths.json')
    insist(doc['sealed']==key and len(doc['pairs'])==2,'path receipt')
    ct=0
    for v in cases('dev')[:2]:
        for b in BACKENDS:
            q=doc['pairs'][v['id']][b]
            insist(b''.join(bytes.fromhex(doc['pieces'][str(x)]) for x in q['ref'][:-1])==v['ref'].encode(),
                   'forced text')
            for name,r in q['arms'].items():
                insist(len(q['ref'])==r['n']==len(r['winner'])==len(r['gap']) and
                       r['trace_abs']==0 and r['trace_changed']==0,'trace parity')
                insist(all(len(t)==24 and all(x==0 for x in t[:14]) for t in r['change_rms']),'earlier changes')
                close(r['final_lens_error'],max(abs(x[-1]-y) for x,y in zip(r['lens'],r['gap'])))
                ct+=r['n']
            insist(q['arms']['undo']['winner']==q['arms']['v134']['winner'],'cancellation')
    return ct


def verify():
    seal=check_catalog()
    results,agreement=validate_runs(seal)
    check_sites('dev-cpu')
    for b in BACKENDS:
        atlas=check_sites('test-'+b)
        near=[v['gap'] for v in results[b]['v134'] if 'near' in v['id']]
        insist(atlas['gaps']==near,'observed and plain fork margins')
    for split in ('dev','test'):
        heads=read(f'heads-{split}.json')
        insist(len(heads['heads'])==14 and heads['selected']==1 and heads['max_gap_drift']<.05,'head selection')
        for entry in heads['heads']+[heads['all_heads']]:
            effects=[(1-2*(i%2))*(x-y) for i,(x,y) in enumerate(zip(heads['baseline'],entry['gaps'],strict=True))]
            close(mean(effects),entry['effect'])
            insist(entry['both']==sum(a>0 and b>0 for a,b in zip(effects[::2],effects[1::2])),'head both')
    n=reverse_check(sha(HERE/'seal.json'))
    tr=cases('test')
    comparison={}
    for b in BACKENDS:
        rows=results[b]
        contrasts=[('direct','trained'),('direct','v134'),('trained','v134'),
                   ('direct','direct_placebo'),('trained','trained_placebo'),
                   ('direct_gate','direct'),('trained_gate','trained')]
        comparison[b]={a+'_vs_'+other:{s:compare(tr,rows[a],rows[other],s) for s in ('near','far','guard')}
                       for a,other in contrasts}
    return dict(registration=registered(),seal=sha(HERE/'seal.json'),agreement=agreement,
                trace_rows=n,comparisons=comparison)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    result=verify()
    if parser.parse_args().record:
        with (HERE/'audit.json').open('xb') as f:
            f.write(encoded(result)+b'\n')
    else:
        insist(read('audit.json')==result,'portable report')
    print(result['agreement'])
    print('paired sign test',result['comparisons']['cpu']['direct_vs_trained']['near'])
    print('E2 verified',result['seal'])
