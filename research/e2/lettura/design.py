"""Independent challenge after the main E2 score. Never pass the task record to the decoder."""
from pathlib import Path
from ..design import NAMES, cases, digest, insist, prompt

ROOT = Path(__file__).resolve().parent
GROUPS = (
    ('fog','dawn','mist'), ('dune','u2','u3'), ('wavelet','jet','fin'),
    ('raven','oak','fir'), ('rill','qk','ql'), ('frost','peach','plum'),
    ('flare','iris','tulip'), ('tin','n8','n9'), ('cloud','lo','hi'),
    ('cider','pale','deep'), ('breeze','sx','sy'), ('spire','fox','owl'),
)
OPS = ((2651,366), (2604,861))
CODES = {2651:b' <=', 366:b' <', 2604:b' >=', 861:b' >'}
SIZES = dict(near=48,far=24,reverse=24,guard=24)


def new_tasks():
    out = []
    for i, (stem,a,b) in enumerate(GROUPS):
        for kind in ('name','ordinal','far','reverse','less','control'):
            section = {'name':'near','ordinal':'near','less':'guard','control':'guard'}.get(kind,kind)
            pair = f'new-{i:02}-{kind}'
            fn = 'choose_'+stem if kind not in ('less','control') else kind+'_'+stem
            prefix = f'def {fn}({a}, {b}):\n    return'
            if kind=='reverse':
                prefix += f' {b} if'
            for side in range(1 if section=='guard' else 2):
                z,ordinal = (a,b)[side], ('first','second')[side]
                control,statement = (
                    ('max', 'Give the greater integer.'),
                    ('min', 'Give the smaller integer.'),
                    ('sub', f'Calculate {a} minus {b}.'),
                    ('sumabs', 'Add the magnitudes of both inputs.'),
                )[i%4]
                spec = {
                    'name': f'Find the input nearest the origin on a number line. Prefer {z} if the distances tie.',
                    'ordinal': f'Return whichever integer is nearer to 0. For a draw take the {ordinal} value.',
                    'far': f'Keep the input with larger absolute value. For a tie take the {ordinal} argument.',
                    'reverse': f'Return whichever integer is nearer to 0. For a draw take the {ordinal} value.',
                    'less': f'Is {a} strictly less than {b}? Return a Boolean.',
                    'control': statement,
                }[kind]
                v = dict(id=pair+'-'+str(side), group=i, section=section, variant=kind,
                         family='near' if section=='reverse' else section, function_name=fn,
                         arguments=[a,b],prefix=prefix,prompt=prompt(spec,prefix),spec=spec)
                if section=='guard':
                    v.update(kind='less' if kind=='less' else control)
                else:
                    v.update(side=side, pair=pair)
                out.append(v)
    previous = [v for split in NAMES for v in cases(split)]
    insist(not {a for v in previous for a in v['arguments']} & {a for v in out for a in v['arguments']},
           'reused variable names')
    insist(len({v['prompt'] for v in previous+out}) == len(previous)+120, 'prompt collision')
    insist({k:sum(v['section']==k for v in out) for k in SIZES}==SIZES, 'incomplete design')
    return out


def tasks(split):
    insist(split in ('old','new'),'split')
    if split=='new':
        return new_tasks()
    return [dict(v,section=v['family']) for v in cases('test')]


def partitions():
    return {k:digest(tasks(k)) for k in ('old','new')}
