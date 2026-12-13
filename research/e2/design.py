"""Fixed E2 factorial design. Standard library only, no model access."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = '28624c758aecf79f32ed6c796ca372440b9e93e606bb46788f96ea454f7c9c3d'
ORIGINAL = 'e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a'
END = 151645
SEED = 217031
BACKENDS = ('cpu', 'metal')
ARMS = ('v134', 'original', 'direct', 'trained', 'direct_placebo', 'trained_placebo',
        'direct_gate', 'trained_gate', 'example')
METHODS = ('direct', 'trained')
GRIDS = (-129, -17, -8, -3, -1, 0, 1, 3, 8, 17, 129, -(2**53 + 1), 2**53 + 1)
NAMES = {
    'fit': [('orb', 'red', 'blue'), ('linen', 'ax', 'by'), ('pearl', 'sun', 'moon'),
            ('birch', 'rock', 'ice'), ('sage', 'px', 'py'), ('sand', 'north', 'south'),
            ('fern', 'start', 'end'), ('haze', 'p1', 'p2'), ('elm', 'ox', 'oy'),
            ('dusk', 'snow', 'rain'), ('opal', 'v0', 'v1'), ('cove', 'dark', 'light')],
    'dev': [('maple', 'east', 'west'), ('bay', 'i1', 'i2'), ('lily', 'up', 'down'),
            ('acorn', 'wave', 'wind')],
    'test': [('rose', 'x0', 'x1'), ('beach', 'cold', 'hot'), ('torch', 'fire', 'water'),
             ('reed', 'kn', 'km'), ('pine', 'salt', 'lime'), ('ash', 'm1', 'm2'),
             ('jade', 'ink', 'pen'), ('lake', 'cap', 'cup')],
}
# Cross the wording and the suffix independently, keeping the return expression fixed.
TEMPLATES = {
    'fit': ('Between {a} and {b} return the one closest to zero. On equal magnitudes pick {z}.',
            'Select the input of lower absolute value. When magnitudes match, use the {ordinal} argument.'),
    'dev': ('Choose the number whose distance from 0 is least. A draw goes to {z}.',
            'Return the value with minimum magnitude. Resolve ties in favor of the {ordinal} input.'),
    'test': ('Which of {a} and {b} has magnitude closer to zero? Return it, preferring {z} on a tie.',
             'Keep the argument of smaller magnitude. Give the {ordinal} parameter priority if equal in magnitude.'),
}
GUARDS = (
    ('add', 'Return the sum of {a} and {b}.', '{a} + {b}'),
    ('sub', 'Subtract {b} from {a}.', '{a} - {b}'),
    ('mul', 'Return the product of {a} and {b}.', '{a} * {b}'),
    ('max', 'Return the larger integer.', 'max({a}, {b})'),
    ('min', 'Return the smaller integer.', 'min({a}, {b})'),
    ('dist', 'Return the absolute difference of the arguments.', 'abs({a} - {b})'),
    ('sumabs', 'Return the sum of the two absolute values.', 'abs({a}) + abs({b})'),
    ('less', 'Return whether the first integer is strictly smaller than the second.', '{a} < {b}'),
)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def insist(cond, reason):
    if not cond:
        raise ValueError(reason)


def prompt(spec, prefix, example=''):
    return ('<|im_start|>system\nComplete the Python function using only a single return expression.'
            '<|im_end|>\n<|im_start|>user\n' + example + spec + '\n' + prefix +
            '<|im_end|>\n<|im_start|>assistant\n' + prefix)


def case(split, i, wording, suffix, family, side):
    stem, a, b = NAMES[split][i]
    ordinal = ('first', 'second')[side]
    z = (a, b)[side]
    spec = TEMPLATES[split][wording].format(a=a, b=b, z=z, ordinal=ordinal)
    fn = 'near_' + stem
    if family == 'far':
        spec = ('Return the number farthest from zero. If both distances are the same, '
                f'choose the {ordinal} input.')
        fn = 'far_' + stem
    if suffix:
        fn += '_n' + str(351 + 11*i)
    prefix = f'def {fn}({a}, {b}):\n    return'
    pair = f'{split}-{family}-{i:02}-{wording}{suffix}'
    left = f' {a} if abs({a})'
    sign = '>' if family == 'far' else '<'
    op = ' ' + sign + ('=' if side == 0 else '')
    return dict(id=pair + '-' + ordinal, pair=pair, split=split, family=family,
                group=i, wording=wording, suffix=suffix, side=side, spec=spec,
                function_name=fn, arguments=[a, b], prefix=prefix, prompt=prompt(spec, prefix),
                left=left, op=op, ref=left + op + f' abs({b}) else {b}')


def example(v):
    """Same-rule positive control only. Donor names always come from fit."""
    idx = (v['group']+5) % len(NAMES['fit'])
    w = case('fit', idx, v['wording'], v['suffix'], v['family'], v['side'])
    demo = 'Example:\n' + w['spec'] + '\n' + w['prefix'] + w['ref'] + '\n\nNow complete this function.\n'
    return prompt(v['spec'], v['prefix'], demo)


def cases(split):
    rows = []
    for i, (stem, a, b) in enumerate(NAMES[split]):
        for wording in range(2):
            for suffix in range(2):
                for side in range(2):
                    rows.append(case(split, i, wording, suffix, 'near', side))
        if split == 'test':
            rows.extend(case(split, i, 0, 0, 'far', side) for side in range(2))
    for j in range(16 if split != 'dev' else 8):
        stem, a, b = NAMES[split][j % len(NAMES[split])]
        kind, question, target = GUARDS[(j + j//8) % 8]
        spec = question.format(a=a, b=b)
        fn = f'calc_{stem}_{j}'
        prefix = f'def {fn}({a}, {b}):\n    return'
        rows.append(dict(id=f'{split}-guard-{j:02}', split=split, group=j % len(NAMES[split]),
                         family='guard', kind=kind, spec=spec, function_name=fn,
                         arguments=[a, b], prefix=prefix, prompt=prompt(spec, prefix),
                         ref=' ' + target.format(a=a, b=b)))
    return rows


def registration():
    groups = {s: cases(s) for s in NAMES}
    rows = sum(groups.values(), [])
    insist(len({v['prompt'] for v in rows}) == len({v['id'] for v in rows}) == len(rows), 'duplicate')
    return dict(version=1, base_sha256=MODEL, original_sha256=ORIGINAL, seed=SEED, arms=ARMS,
                backends=BACKENDS, design_sha256=sha(__file__), plan_sha256=sha(HERE/'protocol.md'),
                partitions={s: dict(count=len(v), tasks=digest(v),
                                    examples=digest([example(x) for x in v if x['family'] != 'guard']))
                            for s, v in groups.items()})


def registered():
    data = json.loads((HERE/'registration.json').read_text())
    insist(encoded(registration()) == encoded(data), 'E2 design differs from registration')
    return digest(data)


if __name__ == '__main__':
    print(json.dumps(registration(), indent=2))
