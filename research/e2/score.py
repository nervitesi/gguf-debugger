"""Portable strict Python scoring. No execution of generated functions."""
import ast
from collections import Counter
import itertools
import math
import operator

from research.e1.score import expression, scalar, Unsupported
from .design import GRIDS, insist


def expected(v,a,b):
    if v['family']=='guard':
        return dict(add=operator.add,sub=operator.sub,mul=operator.mul,max=max,min=min,
                    dist=lambda x,y:abs(x-y),sumabs=lambda x,y:abs(x)+abs(y),less=operator.lt)[v['kind']](a,b)
    if abs(a)==abs(b):
        return (a,b)[v['side']]
    return a if (abs(a)<abs(b)) == (v['family']=='near') else b


def assess(v, text, ended):
    """Require the complete answer to contain just one bounded return, no trailing code."""
    try:
        if len(text)>16384:
            raise Unsupported('length')
        tree = ast.parse(v['prefix']+text)
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
            return dict(reason='extra_code',passed=0,ok=False)
        expr = expression(v,text)
    except (SyntaxError,UnicodeError,ValueError,RecursionError) as error:
        return dict(reason='unsupported' if isinstance(error,Unsupported) else 'syntax',passed=0,ok=False)
    n = 0
    reason = 'ok'
    for a,b in itertools.product(GRIDS,repeat=2):
        target = expected(v,a,b)
        try:
            actual = scalar(expr,dict(zip(v['arguments'],(a,b),strict=True)))
            if type(actual)==type(target) and actual==target:
                n += 1
            elif reason=='ok':
                reason = 'wrong'
        except (ArithmeticError,TypeError,NameError,ValueError,RecursionError):
            reason='unsupported'
    if not ended:
        reason='limit'
    return dict(reason=reason,passed=n,ok=(reason=='ok' and n==len(GRIDS)**2))


def totals(tasks, rows):
    insist(len(rows)==len(tasks) and [r['id'] for r in rows]==[x['id'] for x in tasks], 'coverage')
    out = {}
    for family in ['near','far','guard']:
        subset = [(v,r) for v,r in zip(tasks,rows) if v['family']==family]
        if not subset:
            continue
        def count(field):
            return sum(r[field] for v,r in subset)
        doc = dict(n=len(subset),functions=sum(r['grade']['ok'] for v,r in subset),
                   passed=sum(r['grade']['passed'] for v,r in subset),
                   tokens=sum(r['prompt_tokens']+len(r['generated'])-1 for v,r in subset),
                   ends=count('ended'),status=dict(Counter(r['grade']['reason'] for v,r in subset)))
        if family!='guard':
            both = prefix = forks = signs = reached = exact = 0
            for (v,a),(t,b) in zip(subset[::2],subset[1::2],strict=True):
                insist(v['pair']==t['pair'] and v['side']==0 and t['side']==1, 'pair alignment')
                both += a['grade']['ok'] and b['grade']['ok']
                forks += a['correct'] and b['correct']
                signs += a['gap']>0>b['gap']
                prefix += a['prefix'] and b['prefix']
                reached += a['prefix'] and b['prefix'] and a['correct'] and b['correct']
                exact += a['exact'] and b['exact']
            doc.update(pairs=both,pair_n=len(subset)//2,fork_pairs=forks,sign_pairs=signs,
                       prefix_pairs=prefix,reached_pairs=reached,exact_pairs=exact,
                       fork_correct=count('correct'),mean_signed_gap=math.fsum(
                           (1-2*v['side'])*r['gap'] for v,r in subset)/len(subset))
        out[family]=doc
    return out


def selection(summary):
    return [summary['near']['pairs'], summary['guard']['functions'], summary['near']['fork_pairs']]


def compare(tasks, one,two,family='near'):
    """Positive for the first arm. The unit of the sign test is a name group."""
    delta = Counter()
    wins,loss = [],[]
    ok = {r['id']:r['grade']['ok'] for r in one}
    ref = {r['id']:r['grade']['ok'] for r in two}
    for v in tasks:
        if v['family']!=family or v.get('side',0):
            continue
        ids = [v['id']] if family=='guard' else [v['id'],v['pair']+'-second']
        d = int(all(ok[k] for k in ids))-int(all(ref[k] for k in ids))
        delta[v['group']] += d
        if d:
            (wins if d>0 else loss).append(v.get('pair',v['id']))
    a,b = sum(x>0 for x in delta.values()),sum(x<0 for x in delta.values())
    p = min(1.,2.*sum(math.comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))
    return dict(gained=wins,lost=loss,group_deltas=[delta[k] for k in sorted(delta)],p=p)
