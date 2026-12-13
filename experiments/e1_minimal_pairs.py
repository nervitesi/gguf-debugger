"""E1 preparation: authored minimal-pair variants, oracles, tokenization, checks.

No model forward pass happens here. The only native process is the
vocabulary-only tokenizer (build/bin/gguf-tokenize-parsed, vocab_only=true,
no llama_decode). Fresh24 is never printed: its sealed tasks are scanned only
to count collisions with the authored variants.

Usage:
  python -I -m experiments.e1_minimal_pairs prepare OUT_DIR --data-root ROOT
writes OUT_DIR/e1-minimal-pairs-variants.json and OUT_DIR/e1-minimal-pairs-preparation.json
"""
import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

EOS = 151645
FOLD_SEED = 20261201
WIDTH = 896
PROTECTED_INHERITED = 277
NULL_SPACE_MARGIN = 100  # pre-registered: training constraints <= WIDTH - margin
BASE_MODEL_SHA = '28624c758aecf79f32ed6c796ca372440b9e93e606bb46788f96ea454f7c9c3d'
BASE_MODEL_REL = 'traces/eos-readout/research-v134/mcp-work/2fdbb3231c9149cd92bf7209aeae9895-f16-output-row.gguf'
TOKENIZER_REL = 'build/bin/gguf-tokenize-parsed'
FRESH24_TASKS_REL = 'traces/multiprompt-source/research-v150-cohort/tasks.json'
SYSTEM = 'Complete the Python function using only a single return expression.'

# Eight name-sets per family. Historical pairs for these rules are avoided:
# (n,d), (top,bottom), (a,b), (p,q), (x,y), (first,second).
D_NAMES = [('num', 'den'), ('m', 'k'), ('dividend', 'divisor'), ('lhs', 'rhs'),
           ('u', 'v'), ('total', 'step'), ('n1', 'n2'), ('qa', 'qb')]
T_NAMES = [('left', 'right'), ('alpha', 'beta'), ('g', 'h'), ('s', 't'),
           ('c1', 'c2'), ('ua', 'ub'), ('fa', 'fb'), ('w', 'z')]
D_WORDS = ['share', 'portion', 'chunk', 'spread', 'slice', 'batch', 'span', 'block']
T_WORDS = ['pick', 'select', 'keep', 'choose', 'favor', 'prefer', 'retain', 'take']
CODES = [103, 207, 311, 419, 523, 617, 709, 811]

D_RULE_P1 = {'trunc': 'toward zero', 'floor': 'down, toward negative infinity', 'ceil': 'up, toward positive infinity'}
D_RULE_P2 = {'trunc': 'toward zero', 'floor': 'toward negative infinity', 'ceil': 'toward positive infinity'}
ROLES = {'trunc': 'target', 'floor': 'control', 'ceil': 'test_only_control',
         'tie_first': 'target', 'tie_second': 'control'}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ oracles
def oracle_div(rule, a, b):
    q = Fraction(a, b)
    if rule == 'trunc':
        return int(q)  # Fraction.__int__ truncates toward zero
    if rule == 'floor':
        return math.floor(q)
    if rule == 'ceil':
        return math.ceil(q)
    raise ValueError(rule)


def oracle_tie(rule, a, b):
    if abs(a) < abs(b):
        return a
    if abs(b) < abs(a):
        return b
    return a if rule == 'tie_first' else b


# ------------------------------------------------------------------ authoring
def spec_text(family, rule, phrasing, A, B):
    if family == 'D':
        if phrasing == 'P1':
            return (f'Return {A} divided by {B}, rounded {D_RULE_P1[rule]}, for signed integers {A} and {B}, '
                    f'where {B} is nonzero. Use integer arithmetic only.')
        return (f'Compute the integer quotient of {A} by {B}, rounding {D_RULE_P2[rule]}. '
                f'Both arguments are signed integers and {B} is never zero. Do not convert to float.')
    X = A if rule == 'tie_first' else B
    if phrasing == 'P1':
        return f'Return whichever of {A} and {B} is nearer to zero. If both are equally near, return {X}.'
    return f'Return the argument with the smaller absolute value; an absolute-value tie selects {X}.'


def reference(family, rule, A, B):
    if rule == 'trunc':
        return f' (abs({A})//abs({B})) * (1 if ({A} < 0) == ({B} < 0) else -1)'
    if rule == 'floor':
        return f' {A} // {B}'
    if rule == 'ceil':
        return f' -(-{A} // {B})'
    if rule == 'tie_first':
        return f' {A} if abs({A}) <= abs({B}) else {B}'
    if rule == 'tie_second':
        return f' {A} if abs({A}) < abs({B}) else {B}'
    raise ValueError(rule)


def function_name(family, index, phrasing):
    word = (D_WORDS if family == 'D' else T_WORDS)[index]
    base = f'{word}_quotient' if family == 'D' else f'{word}_nearer'
    return base if phrasing == 'P1' else f'{base}_u{CODES[index]}'


def prompt_text(spec, fname, A, B, preface=''):
    header = f'def {fname}({A}, {B}):\n    return'
    return (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{preface}{spec}\n{header}<|im_end|>\n'
            f'<|im_start|>assistant\n{header}')


def examples(family, rule, index):
    if family == 'D':
        a, b = 29 + 6 * index, 5 + index
        assert a % b != 0
        primary = [(a, b), (a, -b), (-a, b), (-a, -b), (6 * b, -b), (0, b + 6)]
        big = 2 ** 80 + 2 * index + 1
        while big % 7 == 0:
            big += 2
        stress = [(big, 7), (big, -7), (-big, 7), (-big, -7)]
        f = oracle_div
    else:
        k = 31 + 7 * index
        primary = [(-(17 + index), 23 + index), (23 + index, -(17 + index)), (-(23 + index), -(17 + index)),
                   (k, -k), (-k, k), (5 + index, 9 + index)]
        big = 2 ** 40 + index
        stress = [(big, -big), (-big, big), (big, -(big - 1)), (-(big - 1), big), (7, -7), (-1, 1)]
        f = oracle_tie
    as_cases = lambda pairs: [{'arguments': [x, y], 'expected': f(rule, x, y)} for x, y in pairs]
    return as_cases(primary), as_cases(stress)


def fold_partition():
    half_a = sorted(random.Random(FOLD_SEED).sample(range(8), 4))
    return {'A': half_a, 'B': [i for i in range(8) if i not in half_a]}


def build_variants():
    folds = fold_partition()
    half_of = {i: h for h, members in folds.items() for i in members}
    variants = []
    for family, names, rules in (('D', D_NAMES, ['trunc', 'floor', 'ceil']), ('T', T_NAMES, ['tie_first', 'tie_second'])):
        for index, (A, B) in enumerate(names):
            for phrasing in ('P1', 'P2'):
                fname = function_name(family, index, phrasing)
                for rule in rules:
                    spec = spec_text(family, rule, phrasing, A, B)
                    primary, stress = examples(family, rule, index)
                    variants.append({
                        'id': f'{family}{index}{phrasing}-{rule}', 'family': family, 'rule': rule, 'role': ROLES[rule],
                        'name_set': index, 'arguments': [A, B], 'phrasing': phrasing, 'function_name': fname,
                        'half': half_of[index], 'spec': spec, 'prompt': prompt_text(spec, fname, A, B),
                        'prefix': f'def {fname}({A}, {B}):\n    return', 'reference': reference(family, rule, A, B),
                        'examples': primary, 'stress_examples': stress})
    by_id = {v['id']: v for v in variants}
    for v in variants:
        if v['family'] == 'D' and v['rule'] in ('trunc', 'floor'):
            other = 'floor' if v['rule'] == 'trunc' else 'trunc'
            v['pair_id'] = v['id'].rsplit('-', 1)[0] + '-' + other
        elif v['family'] == 'T':
            other = 'tie_second' if v['rule'] == 'tie_first' else 'tie_first'
            v['pair_id'] = v['id'].rsplit('-', 1)[0] + '-' + other
        else:
            v['pair_id'] = None
    # one-shot in-context prompts: the worked example comes from the OTHER half,
    # same family, rule and phrasing, first name-set of that half
    for v in variants:
        donor_index = folds['B' if v['half'] == 'A' else 'A'][0]
        donor = by_id[f"{v['family']}{donor_index}{v['phrasing']}-{v['rule']}"]
        preface = (f"Example of a correct answer:\n{donor['spec']}\n{donor['prefix']}{donor['reference']}\n\n"
                   'Now complete this function.\n')
        v['in_context_donor'] = donor['id']
        v['in_context_prompt'] = prompt_text(v['spec'], v['function_name'], *v['arguments'], preface=preface)
    return variants, folds


# ------------------------------------------------------------------ checks
RUNNER = r'''
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
spec = json.loads(sys.stdin.read())
ns = {"__builtins__": {"abs": abs}}
exec(compile(spec["code"], "<reference>", "exec"), ns)
fn = ns[spec["name"]]
out = []
for a in spec["calls"]:
    v = fn(*a)
    out.append([type(v).__name__, str(v)])
print(json.dumps(out))
'''


def run_reference(v, cases):
    code = v['prefix'] + v['reference']
    spec = json.dumps({'code': code, 'name': v['function_name'], 'calls': [c['arguments'] for c in cases]})
    p = subprocess.run([sys.executable, '-I', '-S', '-c', RUNNER], input=spec, capture_output=True, text=True, timeout=20, check=True)
    return [(t, s) for t, s in json.loads(p.stdout)]


def check_variants(variants):
    report = {'references_pass_own_oracle': 0, 'pairs_discriminative': 0, 'pairs_total': 0, 'failures': []}
    by_id = {v['id']: v for v in variants}
    for v in variants:
        cases = v['examples'] + v['stress_examples']
        got = run_reference(v, cases)
        ok = all(t == type(c['expected']).__name__ and s == str(c['expected']) for (t, s), c in zip(got, cases))
        report['references_pass_own_oracle'] += int(ok)
        if not ok:
            report['failures'].append({'id': v['id'], 'kind': 'reference_vs_oracle'})
    seen = set()
    for v in variants:
        if not v['pair_id'] or v['id'] in seen:
            continue
        w = by_id[v['pair_id']]
        seen |= {v['id'], w['id']}
        report['pairs_total'] += 1
        # each member's reference must fail at least one of the partner's cases
        def fails_partner(x, y):
            cases = y['examples'] + y['stress_examples']
            got = run_reference(x, cases)
            return any(not (s == str(c['expected'])) for (_, s), c in zip(got, cases))
        if fails_partner(v, w) and fails_partner(w, v):
            report['pairs_discriminative'] += 1
        else:
            report['failures'].append({'id': v['id'], 'kind': 'pair_not_discriminative'})
    # minimal-pair property: prompts differ only inside the spec sentence
    for v in variants:
        if v['pair_id']:
            w = by_id[v['pair_id']]
            assert v['prefix'] == w['prefix'] and v['function_name'] == w['function_name']
            assert v['prompt'].replace(v['spec'], '') == w['prompt'].replace(w['spec'], '')
    return report


def tokenize(binary, model, variants):
    entries = []
    for v in variants:
        entries += [{'id': v['id'] + '|p', 'prompt': v['prompt']},
                    {'id': v['id'] + '|pr', 'prompt': v['prompt'] + v['reference']},
                    {'id': v['id'] + '|ic', 'prompt': v['in_context_prompt']},
                    {'id': v['id'] + '|icr', 'prompt': v['in_context_prompt'] + v['reference']}]
    tokens = {}
    with tempfile.TemporaryDirectory() as tmp:
        for start in range(0, len(entries), 128):
            req = Path(tmp) / f'req-{start}.json'
            req.write_text(json.dumps({'model_file': str(model), 'prompts': entries[start:start + 128]}))
            p = subprocess.run([str(binary), str(req)], capture_output=True, text=True, timeout=300, check=True)
            line = [l for l in p.stdout.splitlines() if l.startswith('{')][-1]
            out = json.loads(line)
            assert out['method'] == 'vocabulary_only_parsed_chat' and out['model_forward_passes'] == 0
            tokens.update(out['tokens'])
    problems = []
    for v in variants:
        for prompt_key, full_key, field in (('|p', '|pr', ''), ('|ic', '|icr', 'in_context_')):
            p, pr = tokens[v['id'] + prompt_key], tokens[v['id'] + full_key]
            if pr[:len(p)] != p:
                problems.append({'id': v['id'], 'kind': field + 'boundary_not_preserved'})
                continue
            v[field + 'prompt_token_ids'] = p
            v[field + 'desired_token_ids_including_EOS'] = pr[len(p):] + [EOS]
        if v['in_context_desired_token_ids_including_EOS'] != v['desired_token_ids_including_EOS']:
            problems.append({'id': v['id'], 'kind': 'in_context_reference_tokens_differ'})
    by_id = {v['id']: v for v in variants}
    for v in variants:
        if v['pair_id']:
            a, b = v['desired_token_ids_including_EOS'], by_id[v['pair_id']]['desired_token_ids_including_EOS']
            v['pair_fork_index'] = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        else:
            v['pair_fork_index'] = None
    return problems


def feasibility(variants, folds):
    out = {}
    for half in ('A', 'B'):
        train = [v for v in variants if v['half'] == half and v['rule'] != 'ceil']
        states = sum(len(v['desired_token_ids_including_EOS']) for v in train)
        constraints = states + PROTECTED_INHERITED
        out['fit_on_' + half] = {'training_variants': len(train), 'training_states': states,
                                 'constraints_with_277_protected': constraints,
                                 'null_space_dimension_upper_bound': WIDTH - constraints,
                                 'within_preregistered_margin': constraints <= WIDTH - NULL_SPACE_MARGIN}
    return out


def history_collisions(root, variants):
    names = sorted({v['function_name'] for v in variants})
    prompts = {v['prompt'] for v in variants}
    files = sorted((root / 'experiments').glob('*.json'))
    files += sorted((root / 'traces').glob('**/protocol.json')) + sorted((root / 'traces').glob('**/tasks.json'))
    files = [f for f in files if FRESH24_TASKS_REL not in str(f)]
    name_hits, prompt_hits = {}, 0
    for f in files:
        try:
            text = f.read_text(errors='replace')
        except OSError:
            continue
        for n in names:
            if f'def {n}(' in text:
                name_hits[n] = name_hits.get(n, 0) + 1
        prompt_hits += sum(1 for p in prompts if json.dumps(p)[1:-1] in text)
    return {'files_scanned': len(files), 'function_name_collisions': name_hits, 'identical_prompt_occurrences': prompt_hits}


def fresh24_collisions(root, variants):
    """Counts only. Nothing from the sealed file is returned or printed."""
    # Raw substring search on the file text: independent of its JSON layout and
    # never parsed into anything that is returned.
    text = (root / FRESH24_TASKS_REL).read_text(errors='replace')
    esc = lambda s: json.dumps(s)[1:-1]
    names = {x['function_name'] for x in variants}
    refs = {x['reference'] for x in variants}
    pairs = {tuple(x['arguments']) for x in variants}
    return {'sealed_file_sha256': sha256_file(root / FRESH24_TASKS_REL),
            'function_name_collisions': sum(1 for n in names if f'def {n}(' in text or f'"{n}"' in text),
            'identical_prompts': sum(1 for v in variants if esc(v['prompt']) in text),
            'identical_references': sum(1 for r in refs if esc(r) in text),
            'argument_pair_overlaps': sum(1 for a, b in pairs if f'["{a}", "{b}"]' in text or f'["{a}","{b}"]' in text),
            'content_printed': False}


def prepare(out_dir, root):
    out_dir, root = Path(out_dir), Path(root)
    model, binary = root / BASE_MODEL_REL, root / TOKENIZER_REL
    model_sha = sha256_file(model)
    if model_sha != BASE_MODEL_SHA:
        raise ValueError('Base model hash differs')
    variants, folds = build_variants()
    checks = check_variants(variants)
    problems = tokenize(binary, model, variants)
    feas = feasibility(variants, folds)
    hist = history_collisions(root, variants)
    fresh = fresh24_collisions(root, variants)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {'method': 'E1_minimal_pairs_authored_variants_v1', 'fold_seed': FOLD_SEED, 'folds': folds,
               'variants': variants}
    vpath = out_dir / 'e1-minimal-pairs-variants.json'
    vpath.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    counts = {}
    for v in variants:
        key = v['family'] + '/' + v['rule']
        counts[key] = counts.get(key, 0) + 1
    receipt = {'status': 'prepared_not_frozen_no_model_forward_pass',
               'variants_file_sha256': sha256_file(vpath), 'variant_counts': counts, 'total_variants': len(variants),
               'held_out_pairs_total': sum(1 for v in variants if v['pair_id']) // 2,
               'base_model': BASE_MODEL_REL, 'base_model_sha256': model_sha,
               'tokenizer_binary_sha256': sha256_file(binary), 'model_forward_passes': 0,
               'oracle_checks': checks, 'tokenization_problems': problems,
               'pair_fork_index_counts': _fork_counts(variants), 'feasibility': feas,
               'history_collisions': hist, 'fresh24_collisions_counts_only': fresh,
               'code_sha256': sha256_file(Path(__file__))}
    (out_dir / 'e1-minimal-pairs-preparation.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps({k: receipt[k] for k in receipt if k not in ('oracle_checks',)} | {'oracle_failures': checks['failures']}, indent=1))
    return receipt


def _fork_counts(variants):
    out = {}
    for v in variants:
        if v['pair_id']:
            key = v['family'] + ':' + str(v['pair_fork_index'])
            out[key] = out.get(key, 0) + 1
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare'])
    parser.add_argument('out_dir')
    parser.add_argument('--data-root', default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    prepare(args.out_dir, args.data_root)
