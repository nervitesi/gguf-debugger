"""Verify the frozen E2 results, post-hoc controls and viewer with the standard library."""
import argparse
from pathlib import Path
import math

from .design import BACKENDS, HERE, MODEL, REPO, cases, digest, encoded, insist, registered, sha
from .verify import read, verify
from .view import html


def uniform_weights(doc):
    """Check all ties on the observed prompts and the all-ones LoRA control."""
    n = doc['vocabulary']
    samples = cases('fit')[:2] + [cases('fit')[-16]]
    runs = doc['runs']
    insist(n == 151936 and doc['design']==registered() and doc['program']==sha(HERE/'ones.py'), 'ones source')
    for key, size in (('ones',630167424), ('f32',630167424), ('readout',896*n), ('lora_ones',3584)):
        insist(runs[key]['count']==size, 'changed coefficient count')
    for key in ('base', 'ones', 'f32', 'readout', 'lora_ones'):
        for backend in BACKENDS:
            z = runs[key][backend]
            if key in ('ones','f32') and backend=='metal':
                insist(not z['finite'] and z['completed']==[] and z['diagnostic']['first_observed']=='ffn_out-0'
                       and z['diagnostic']['stats']['infinity_count']==62*896, 'Metal overflow')
                continue
            insist(z['finite'] and z['device']==('CPU' if backend=='cpu' else 'MTL0'), 'device')
            for v, steps, row in zip(samples, (6,6,4), z['rows'], strict=True):
                insist(row['id']==v['id'] and steps==row['steps']==len(row['spans'])==len(row['winners']), 'frame count')
                if key in ('base','lora_ones'):
                    insist(row['distinct_last']>1 and min(row['spans'])>0, 'nonuniform control')
                    continue
                insist(row['distinct_last']==1 and row['winners']==[0]*steps and row['spans']==[0.]*steps
                       and row['last_range'][0]==row['last_range'][1]
                       and math.isclose(row['top_probability_last'],1/n,rel_tol=1e-14), 'uniform vocabulary')
                if key!='readout':
                    insist(row['last_range']==[896.,896.], 'uniform score')
    return dict(vocabulary=n, probability=1/n, positions=16)


def precision(doc):
    """Check measured counts against the first feed-forward layer's elementary products."""
    row = cases('fit')[0]
    trial = read('ones.json')
    insist(doc['first_trial']==sha(HERE/'ones.json') and doc['program']==sha(HERE/'precision.py')
           and doc['original']==MODEL and doc['id']==row['id'] and len(doc['tokens'])==62
           and doc['design']==registered() and doc['native_sha256']==trial['native_sha256']
           and doc['prompt_sha256']==digest(row['prompt'])
           and doc['temporary_models']['ones']==trial['runs']['ones']['sha256'], 'precision sources')
    runs = doc['runs']
    batches = (1,8,9,16,17,62)
    targets = {'cpu': ('cpu', 62, 1)}
    for n in batches:
        key = 'metal_'+str(n)
        targets[key] = ('metal', n, 1)
        insist({k:v for k,v in runs[key].items() if k!='nodes'}==runs[key+'_plain'], 'observer parity')
    for s in (20,21):
        for backend in BACKENDS:
            targets[f'up_{s}_{backend}'] = (backend, 62, s/256)
    insist(set(runs)==set(targets)|{'metal_'+str(n)+'_plain' for n in batches}, 'precision arms')
    for key, (backend, n, scale) in targets.items():
        r = runs[key]
        steps = 63-n
        product = 896**2 * scale
        # These are observations specific to the tested M1 Max and pinned build.
        failed = backend=='metal' and n in (17,62) and product>65504
        good = 0 if failed else steps
        insist((r['backend'],r['prefill'],r['rows'])==(backend,n,steps) and
               r['finite_rows']==r['constant_rows']==good and r['nan']==(steps-good)*151936 and
               r['inf']==0 and r['last']==(None if failed else 896.), 'precision rows')
        for node, count, value in (('ffn_gate-0',62*4864,896), ('ffn_up-0',62*4864,896*scale),
                                   ('ffn_swiglu-0',62*4864,product), ('ffn_out-0',62*896,4864*product),
                                   ('result_norm',steps*896,1)):
            inf = n*896 if failed and node=='ffn_out-0' else 0
            nan = count if failed and node=='result_norm' else 0
            valid = count-inf-nan
            bound = value if valid else None
            insist(r['nodes'][node]==dict(count=count,finite_count=valid,min=bound,max=bound,
                                           infinity_count=inf,nan_count=nan), 'precision node '+node)
    return dict(conditions=len(runs), batches_with_ties=[n for n in batches if runs['metal_'+str(n)]['finite_rows']],
                batches_with_nan=[n for n in batches if runs['metal_'+str(n)]['nan']])


def by_wording(backend):
    tasks = cases('test')
    learned = read('runs/'+backend+'-trained.json')['rows']
    gate = read('runs/'+backend+'-trained_gate.json')['rows']
    near = [(v,r,g) for v,r,g in zip(tasks,learned,gate,strict=True) if v['family']=='near']
    report = {}
    for i, label in enumerate(('name','ordinal')):
        ok = [r['grade']['ok'] for v,r,_ in near if v['wording']==i]
        insist(len(ok)==32, 'wording coverage')
        report[label] = dict(first=sum(ok[::2]),second=sum(ok[1::2]),
                             pairs=sum(a and b for a,b in zip(ok[::2],ok[1::2])))
    report['detector'] = dict(free=sum(any(x>=.5 for x in g['gate']) for _,_,g in near),
                              fork=sum(g['fixed_gate'][-1]>=.5 for _,_,g in near),
                              early=sum(any(x>=.5 for x in g['fixed_gate'][:-1]) for _,_,g in near))
    return report


def records():
    paths = [REPO/'native/e2.cpp', HERE.parent/'e1/score.py']
    for pat in ('*.py','*.html','*.png','*.json','runs/*.json','protocol.md','secondary.md'):
        paths.extend(HERE.glob(pat))
    return sorted(p.relative_to(REPO).as_posix() for p in paths if p!=HERE/'closure.json')


def main(record=False):
    if record:
        paths = records()
    else:
        expected = read('closure.json')
        paths = expected['files']
    files = {}
    for name in paths:
        p = Path(name)
        insist(not p.is_absolute() and '..' not in p.parts, 'path')
        files[name] = sha(REPO/p)
        if not record:
            insist(files[name]==expected['files'][name], 'file changed '+name)
    audit = verify()
    insist(audit==read('audit.json'), 'main audit')
    insist(html()==(HERE/'atlas.html').read_text(), 'viewer')
    result = dict(files=files,seal=audit['seal'],ones=uniform_weights(read('ones.json')),
                  precision=precision(read('precision.json')),wording={b:by_wording(b) for b in BACKENDS})
    if record:
        with (HERE/'closure.json').open('xb') as f:
            f.write(encoded(result)+b'\n')
    else:
        insist(result==expected,'final report')
    print('E2 OK',len(files),'SHA-256',sha(HERE/'closure.json'))
    print(audit['agreement'])
    print(result['wording'])
    print(result['ones'], result['precision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true', help='First write only')
    main(parser.parse_args().record)
