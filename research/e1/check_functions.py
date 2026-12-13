"""Post-hoc E1 falsification on saved text only. Never execute generated programs."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path

from . import score


HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parents[1] / 'experiments/e1-minimal-pairs-variants.json'
FIXED = {
    'base': 'a40e21c1805630fb9f1980fe7bde264566627f845987f8bb210a1a13ef6ef05c',
    'in_context': '220b2db1ff8b23e72681a26e2b8349ce1115e09546a86009a5d2f0c047c923a6',
    'variants': '4738fae998d4b3fb211a6b41ba9981bc6bf538a1b1d75678c4332ef580d18647',
}


def domain():
    points = set(range(-16, 17))
    for k in (31, 53, 63, 80, 127):
        for d in (-1, 0, 1):
            x = 2 ** k + d
            points.update([x, -x])
    return sorted(points, key=lambda x: (abs(x), x))


def oracle(rule, a, b):
    if rule == 'tie_first':
        return b if abs(b) < abs(a) else a
    if rule == 'tie_second':
        return a if abs(a) < abs(b) else b
    rounding = {'ceil': math.ceil, 'floor': math.floor, 'trunc': int}
    return rounding[rule](Fraction(a, b))


@lru_cache(maxsize=5)
def cases(rule):
    division = rule in ('ceil', 'floor', 'trunc')
    pairs = sorted(itertools.product(domain(), repeat=2), key=lambda ab: max(map(abs, ab)))
    return [(a, b, oracle(rule, a, b)) for a, b in pairs if not division or b]


def evaluate(v, text):
    try:
        expr = score.expression(v, text)
    except SyntaxError:
        return 'syntax', None
    except score.Unsupported:
        return 'unknown', None
    same = ast.dump(expr) == ast.dump(score.expression(v, v['reference']))
    return ('same_ast' if same else 'different_ast'), expr


def grid(v, text):
    kind, expr = evaluate(v, text)
    totals = Counter(passed=0, failed=0, unknown=0)
    first = None
    for a, b, expected in cases(v['rule']):
        if expr is None:
            result = kind
        else:
            try:
                result = score.scalar(expr, dict(zip(v['arguments'], (a, b), strict=True)))
            except score.Unsupported:
                result = 'unknown'
            except (TypeError, NameError, ZeroDivisionError, OverflowError, ValueError) as e:
                result = type(e).__name__
        if result == 'unknown':
            totals['unknown'] += 1
        elif type(result) is int and result == expected:
            totals['passed'] += 1
        else:
            totals['failed'] += 1
            if first is None:
                # Use decimal strings so browser clients do not round 127-bit integers.
                first = dict(a=str(a), b=str(b), expected=str(expected), observed=str(result))
    return dict(expression=kind, first_failure=first,
                all_pass=not (totals['failed'] or totals['unknown']), **totals)


def evaluate_saved(variants, rows):
    counts = Counter()
    details = {}
    if len(rows) != len(variants) or set(variants) != {r['id'] for r in rows}:
        raise ValueError('Incomplete outputs')
    for row in rows:
        key, text = row['id'], row['completion']
        v = variants[key]
        ended = row['stop'] == 'eog'
        primary = score.grade(v, text, ended)
        if primary != row['assessment']:
            raise ValueError('Changed registered assessment')
        res = grid(v, text)
        extra = len(text.rstrip().splitlines()) > 1
        previous = primary['all_pass_and_eog']
        passed = previous and res['all_pass']
        details[key] = dict(extra_lines=extra, **res)
        counts.update({k: res[k] for k in ('passed', 'failed', 'unknown')})
        counts.update(registered_ended=previous, registered_with_extra_lines=previous and extra,
                      registered_clean=previous and not extra,
                      registered_same_ast=previous and res['expression'] == 'same_ast',
                      registered_with_counterexample=previous and res['failed'] > 0,
                      extended_ended=passed, extended_clean=passed and not extra)
    for name in ('extended_ended', 'extended_clean'):
        def complete(k):
            return ((name == 'extended_ended' or not details[k]['extra_lines'])
                    and details[k]['all_pass'] and originals[k])
        originals = {r['id']: r['assessment']['all_pass_and_eog'] for r in rows}
        counts[name + '_pairs'] = sum(complete(k) and complete(v['pair_id'])
                                      for k, v in variants.items() if v['role'] == 'target')
    return dict(totals=dict(counts), rows=details)


def saved(path, name):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != FIXED[name]:
        raise ValueError('Unrecognized original ' + name)
    return json.loads(data)


def compute():
    variants = {v['id']: v for v in saved(VARIANTS, 'variants')['variants']}
    batches = {}
    for key in ('base', 'in_context'):
        data = saved(HERE / 'free' / (key + '.json'), key)
        batches[key] = evaluate_saved(variants, data['rows'])
    return dict(exploratory=True, inputs_sha256=FIXED, values=list(map(str, domain())), arms=batches)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--json', action='store_true', help='Print the recomputed report to stdout.')
    result = compute()
    if args.parse_args().json:
        print(json.dumps(result, indent=1, allow_nan=False))
    else:
        if result != json.loads((HERE / 'check_functions.json').read_bytes()):
            raise ValueError('Saved report differs')
        for arm, report in result['arms'].items():
            print(arm, report['totals'])
