"""Recheck the published Fresh24 cohort offline with the standard library.

This is a fixed-data cross-check, not a general Python interpreter. Nothing
from a completion is imported, compiled as executable code or executed.
"""
import ast
from collections import Counter
import hashlib
import json
import operator
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODELS = ('base', 'incumbent', 'candidate')
BACKENDS = ('CPU', 'Metal')
DIGESTS = {
    'plan.json': '9711f6ea2942a4c02ee82426034689e0b46fcd79ebf2e115425deef432e6048b',
    'tasks.json': '56ddcdb65a4bcf157076a7fb0153f0407ccc705dd762c2139edc72bef6f75337',
    'base-checkpoint.json': '275f4c68d9f9ee18a437a3d9b116a5afffc2e908192d02a62af21cda2339b9e9',
    'incumbent-checkpoint.json': '4f192eefccc9051b8fef02e8be4d0045bfd09b079d6000a40abf5f4ccb0ee682',
    'candidate-checkpoint.json': '74c5c4137a7118c588498a86c6b7cea44f6c250fbf4a8757e03c5edef6b90935',
    'outcomes.json': '4dacb11f6695a8780b07f9c75374a995323ca782bd1c7282c98b3e54b57d7821',
    'forks.json': 'd089f7d051e15e843dedda6561e670a62a064eb015d0fc373d7d9f13e16a7040',
}


def require(ok, label):
    if not ok:
        raise ValueError(f'Fresh24 mismatch at {label}')


def same(actual, expected_value, label):
    # JSON equality with strict booleans and integers, including in nested records.
    require(json.dumps(actual, sort_keys=True, allow_nan=False)
            == json.dumps(expected_value, sort_keys=True, allow_nan=False), label)


def load(name, directory=HERE):
    data = (directory / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == DIGESTS[name], name)
    return json.loads(data)


def truncation(a, b):
    magnitude, _ = divmod(abs(a), abs(b))
    return -magnitude if (a < 0) != (b < 0) else magnitude


def ceiling(a, b):
    q, remainder = divmod(a, b)
    return q + int(remainder != 0)


def expected(kind, xs):
    a, *tail = xs
    if kind == 'square':
        return a * a
    b, *tail = tail
    if kind == 'odd':
        return sum(x & 1 for x in xs)
    if kind == 'opposition':
        return a * b < 0
    if kind == 'floor':
        return divmod(a, b)[0]
    if kind == 'trunc':
        return truncation(a, b)
    if kind == 'trunc_twice':
        return 2 * truncation(a, b)
    if kind == 'trunc_flipped':
        return -truncation(a, b)
    if kind == 'ceil':
        return ceiling(a, b)
    if kind == 'ceil_negated':
        return -ceiling(a, b)
    if kind == 'ceil_double':
        return ceiling(a + a, b)
    c, = tail
    if kind == 'trunc_difference':
        return truncation(a - b, c)
    if kind == 'trunc_product':
        return truncation(a * b, c)
    if kind == 'ceil_sum':
        return ceiling(a + b, c)
    if kind == 'ceil_difference':
        return ceiling(a - b, c)
    raise ValueError(f'Unexpected rule {kind}')


OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Lt: operator.lt, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
}


def scalar(node, values, allow_power=False):
    """Interpret only the scalar nodes found in the sealed first return lines."""
    def value(child):
        return scalar(child, values, allow_power)

    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -value(node.operand)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            # Two observed shapes, with strictly bounded exponents. Diagnostic only.
            if allow_power and ast.unparse(node) == 'integer ** 2':
                return values['integer'] * values['integer']
            if allow_power and ast.unparse(node) == '10 ** scale' and abs(values['scale']) <= 19:
                return 10 ** values['scale']
            raise ValueError('Uncovered power')
        return OPERATIONS[type(node.op)](value(node.left), value(node.right))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        return OPERATIONS[type(node.ops[0])](value(node.left), value(node.comparators[0]))
    if isinstance(node, ast.IfExp):
        return value(node.body if value(node.test) else node.orelse)
    if isinstance(node, ast.BoolOp):
        for part in node.values:
            result = value(part)
            if bool(result) == isinstance(node.op, ast.Or):
                break
        return result
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ('abs', 'int') and len(node.args) == 1 and not node.keywords):
        return {'int': int, 'abs': abs}[node.func.id](value(node.args[0]))
    raise ValueError(f'Unexpected expression node {type(node).__name__}')


def score(task, completion):
    # All 96 extracted return expressions fit on the first line. Never run
    # trailing examples, markdown fences, comments or test code from a reply.
    source = (task['partial_expression'] + completion.partition('\n')[0]).strip()
    expression = ast.parse(source, mode='eval').body
    power = any(isinstance(n, ast.Pow) for n in ast.walk(expression))
    flags = []
    for case in task['examples'] + task['stress_examples']:
        args = case['arguments']
        target = expected(task['kind'], args)
        same(case['expected'], target, task['name'] + ' reference')
        values = dict(zip(task['arguments'], args, strict=True))
        actual = scalar(expression, values, allow_power=power)
        flags.append('pass' if type(actual) is type(target) and actual == target else 'fail')
    # Never substitute a later diagnostic result into the frozen comparison.
    return (['unknown'] * 10, flags) if power else (flags, None)


def check_case(task, row):
    name = task['name']
    same(row['condition'], task['condition'], name + ' condition')
    same(row['completion'].encode().hex(), row['completion_hex'], name + ' bytes')
    ids = row['token_ids']
    n = len(ids)
    require(1 <= n <= 64 and all(type(i) is int and 0 <= i < 151936 for i in ids)
            and 151645 not in ids[:-1], name + ' tokens')
    ended = ids[-1] == 151645
    same(row['stop_reason'], 'eog' if ended else 'token_limit', name + ' stop')
    require(ended or n == 64, name + ' cutoff')
    flags, extra = score(task, row['completion'])
    same(row['flags'], flags, name + ' example flags')
    primary = flags[:8] == ['pass'] * 8
    immediate = ended and n == 1 and row['completion'] == ''
    condition = task['condition']
    success = primary and ended
    if condition == 'conditioned_stop':
        success = success and immediate
    if condition == 'conditioned_continue':
        success = success and bool(row['completion'].strip())
    metrics = {part + '_' + flag: subset.count(flag)
               for part, subset in (('primary', flags[:8]), ('stress', flags[8:]))
               for flag in ('pass', 'fail', 'unknown')}
    metrics.update(contexts=1, primary_functional=int(primary),
                   primary_functional_and_EOG=int(primary and ended),
                   all_examples_known_pass=int(flags == ['pass'] * 10),
                   condition_primary_success=int(success), immediate_EOG=int(immediate),
                   cutoff=int(not ended), generated_tokens_including_EOG=n,
                   content_tokens=n - int(ended))
    same(row['metrics'], metrics, name + ' metrics')
    prompt = len(task['prompt_token_ids'])
    costs = {'forward_input_tokens': prompt + n - 1, 'decode_calls': (prompt + 63) // 64 + n - 1}
    same(row['costs'], costs, name + ' work')
    return {**metrics, **costs, 'all10_and_EOG': int(ended and flags == ['pass'] * 10)}, extra


def paired(before, after):
    """Use only the official flags that were independently checked above."""
    a, b = before['flags'], after['flags']
    old = a == ['pass'] * 10
    new = b == ['pass'] * 10
    old_end = before['stop_reason'] == 'eog'
    new_end = after['stop_reason'] == 'eog'
    full = before['condition'] == 'full_return'
    transitions = Counter(zip(a, b))
    return {
        'regressions': transitions['pass', 'fail'], 'gains': transitions['fail', 'pass'],
        'introduced_unknowns': transitions['pass', 'unknown'] + transitions['fail', 'unknown'],
        'unknown_pairs': sum(n for pair, n in transitions.items() if 'unknown' in pair),
        'full_semantic_complete_gains': int(full and 'fail' in a and new and new_end),
        'full_complete_losses': int(full and old and old_end and not (new and new_end)),
        'termination_only_gains': int(full and old and new and not old_end and new_end),
        'provided_condition_losses': int(not full and before['metrics']['condition_primary_success']
                                         and not after['metrics']['condition_primary_success']),
    }


def check_split(left, right, forks, edited=None):
    """Bind the first divergence to the common generated prefix and token IDs."""
    a, b = left['token_ids'], right['token_ids']
    if a == b:
        same(left['completion_hex'], right['completion_hex'], 'equal IDs')
        return len(a), False
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    require(k is not None, 'incomplete trajectory')
    key = (left['task'], left['model'], left['backend'], right['model'], right['backend'])
    entry = forks.pop(key)
    same(entry['step_1based'], k + 1, 'first difference')
    ids = [a[k], b[k]]
    same(entry['token_ids_left_right'], ids, 'winning tokens')
    same(entry['edited_winners'], None if edited is None else [x in edited for x in ids], 'edits')
    margins = [x - y for x, y in entry['logits_by_side']]
    same(entry['margin_left_minus_right'], margins, 'margins')
    require(len(margins) == 2 and margins[0] >= 0 >= margins[1], 'winning side')
    return k + 1, True


def compare_all(tasks, rows, report, evidence):
    forks = evidence['backend_first_differences'] + evidence['candidate_first_differences']
    index = {(entry['task'], *entry['left'], *entry['right']): entry for entry in forks}
    require(len(index) == len(forks), 'duplicate split')
    comparisons = []
    differences = []
    pairs = {b: {g: Counter() for g in MODELS[:2]} for b in BACKENDS}
    shared = 0
    for task in tasks:
        name = task['name']
        for backend in BACKENDS:
            after = rows['candidate', backend, name]
            for control in MODELS[:2]:
                before = rows[control, backend, name]
                n, different = check_split(before, after, index, report['edited_rows_vs_candidate'][control])
                shared += n
                detail = paired(before, after)
                pairs[backend][control].update(detail)
                comparisons.append({'task': name, 'backend': backend, 'control': control,
                                    'condition': task['condition'], 'paired': detail,
                                    'shared_input_unedited_FULL_byte_exact_rows': n,
                                    'same_reply': not different})
        for group in MODELS:
            _, changed = check_split(rows[group, 'CPU', name], rows[group, 'Metal', name], index)
            if changed:
                differences.append({'model': group, 'task': name})
    require(not index, 'unmatched split')
    same(report['all_comparisons'], comparisons, '64 comparisons')
    same(report['paired_examples_by_backend_and_control'], pairs, 'paired totals')
    same(report['backend_reply_differences'], differences, 'backend differences')
    same(report['all_unedited_shared_input_FULL_byte_exact_rows'], shared, 'shared inputs')
    same(evidence['unedited_exact_shared_rows'], shared, 'shared rows in fork report')
    return pairs


def gates(pairs, work):
    quality, efficiency = {}, {}
    for backend in BACKENDS:
        checks = pairs[backend]
        quality[backend] = all(
            checks[g]['full_semantic_complete_gains'] >= 1
            and not any(checks[g][key] for key in ('regressions', 'introduced_unknowns',
                        'full_complete_losses', 'provided_condition_losses'))
            for g in MODELS[:2])
        costs = work[backend]
        delta = [costs['candidate'][key] - costs[g][key]
                 for g in MODELS[:2] for key in ('forward_input_tokens', 'decode_calls')]
        efficiency[backend] = quality[backend] and max(delta) <= 0 and min(delta) < 0
    return {'finite_quality_by_backend': quality, 'finite_efficiency_by_backend': efficiency,
            'finite_quality_pass': all(quality.values()), 'finite_efficiency_pass': all(efficiency.values())}


def verify(directory=HERE):
    plan = load('plan.json', directory)
    tasks = load('tasks.json', directory)
    report = load('outcomes.json', directory)
    evidence = load('forks.json', directory)
    same(plan['tasks_sha256'], DIGESTS['tasks.json'], 'task commitment')
    same(plan['strata'], Counter(t['condition'] for t in tasks), 'strata')
    require(len({t['name'] for t in tasks}) == len(tasks) == 16, 'tasks')
    for task in tasks:
        require(task['role'] == 'fresh24_permanently_NEVERFIT'
                and len(task['examples']) == 8 and len(task['stress_examples']) == 2,
                task['name'] + ' cohort')
    for record in (report, evidence):
        same(record['protocol_sha256'], plan['protocol_sha256'], 'protocol commitment')
    rows = {(r['model'], r['backend'], r['task']): r for r in report['all_outcomes']}
    require(len(rows) == len(report['all_outcomes']) == plan['planned'] == 96, '96 unique cases')
    same([report[key] for key in ('new_native_generations', 'new_models', 'new_fits',
                                  'general_promotion')], [96, 0, 0, False], 'scope')

    totals, summary = {}, {}
    work = {b: {g: Counter() for g in MODELS} for b in BACKENDS}
    for i, group in enumerate(MODELS, 1):
        receipt = load(group + '-checkpoint.json', directory)
        same(receipt['protocol_sha256'], plan['protocol_sha256'], group + ' protocol')
        same(receipt['model_sha256'], plan['model_sha256'][group], group + ' model')
        same([receipt[k] for k in ('group', 'native_attempted', 'native_completed', 'total_completed',
                                   'CPU', 'Metal', 'retries', 'offload_checks')],
             [group, 32, 32, 32 * i, 16, 16, 0, 16], group + ' collection')
        names = {f'{group}-{j:02d}-{b}' + ext for j in range(16) for b in BACKENDS
                 for ext in ('.log', '.jsonl', '.jsonl.logits.bin')}
        require(names == set(receipt['outputs']), group + ' output inventory')
        for backend in BACKENDS:
            key = backend + '/' + group
            counts = Counter()
            extra = {}
            for task in tasks:
                row = rows[group, backend, task['name']]
                metrics, diagnostic = check_case(task, row)
                totals.setdefault(key + '/' + task['condition'], Counter()).update(metrics)
                work[backend][group].update(row['costs'])
                counts.update(row['flags'])
                counts.update(tokens=len(row['token_ids']), cutoffs=metrics['cutoff'])
                if diagnostic is not None:
                    extra[task['name']] = diagnostic.count('pass')
            summary[key] = {'official': dict(counts), 'work': dict(work[backend][group]),
                            'full_return_all10_and_eog': totals[key + '/full_return']['all10_and_EOG'],
                            'post_hoc_passes_on_unknowns_only': extra}
    same(report['totals'], totals, '18 strata')
    same(report['actual_work_by_backend_and_model'], work, 'costs')
    same(evidence['greedy_steps'], sum(s['official']['tokens'] for s in summary.values()), 'total tokens')
    pairs = compare_all(tasks, rows, report, evidence)
    decision = gates(pairs, work)
    for name, result in decision.items():
        same(report[name], result, name)
    return {'models': summary, 'comparisons': pairs, **decision}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2, allow_nan=False))
