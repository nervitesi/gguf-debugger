"""Reconcile native E1 candidates with V134 only on paired, held-out variants."""
import argparse
from collections import Counter
import json
import math

from . import check_functions as wider, score, verify as v
from .verify import HERE, check, digest, equal, read


def native(name, fit, result, model):
    check(result['arm'] == name and result['passed'] is True and result['primary_sha256'] == v.PRIMARY
          and result['original_source_sha256'] == model != result['model_sha256'], 'Admission identity')
    equal(result['edited_ids'], fit['active_ids'], 'Admission edits')
    cases = result['contexts']
    protected = [x for x in cases if x['group'] == 'protected']
    training = [x for x in cases if x['group'] == 'training']
    equal([x['id'] for x in training], fit['training_ids'], 'Training data')
    count = len(cases)
    check(count == len({x['id'] for x in cases}) == 73 + len(training)
          and result['training_contexts'] == len(training)
          and len(protected) == result['protected_contexts'] == 73
          and all(x['backend'] == 'CPU' for x in training)
          and Counter(x['backend'] for x in protected) == {'CPU': 38, 'Metal': 35}, 'Backend coverage')
    check(sum(x['positions'] for x in protected) == result['protected_states'] == 277
          and sum(x['positions'] for x in training) == result['training_states'] == fit['states'] - 277,
          'State coverage')
    files = {f'{i:03d}-{mode}{ext}' for i in range(count) for mode in ('on', 'off')
             for ext in ('.log', '.jsonl', '.jsonl.logits.bin', '.jsonl.data.bin')
             if mode == 'on' or ext != '.jsonl.data.bin'}
    check(files == set(result['files']) and result['native_completed'] == result['native_attempted'] == 2*count
          and result['unedited_bit_exact'] is True and result['off_on_identical'] is True, 'Paired tracing')
    check(all(0 <= x['drift'] <= .001 for x in cases)
          and max(x['drift'] for x in cases) == result['maximum_native_drift'], 'Native drift')
    for x in cases:
        if name.startswith('placebo') or x['group'] == 'protected':
            check(x['margin'] is None, 'Unexpected teacher margin')
        else:
            check(x['margin'] >= 1., 'Teacher margin')
    equal(min((x['margin'] for x in cases if x['margin'] is not None), default=None),
          result['minimum_margin'], 'Minimum margin')
    return dict(calls=2*count, cpu=2*sum(x['backend'] == 'CPU' for x in cases),
                metal=2*sum(x['backend'] == 'Metal' for x in cases), drift=result['maximum_native_drift'],
                margin=result['minimum_margin'], rows=len(result['edited_ids']), cells=result['changed_cells'],
                sha256=result['model_sha256'])


def compare_free(before, after, edited):
    """The first split uses a shared input. Later states may differ."""
    a, b = before['token_ids'], after['token_ids']
    i = v.first_difference(a, b)
    comp = after['comparison']
    check(comp['reference'] == 'base_free' and comp['unedited_words_different'] == 0, 'Non-edited scores')
    if i is None:
        check(a == b and comp['split'] is None and comp['shared_rows'] == len(a), 'Unexpected split')
        return
    split = comp['split']
    check(i+1 == comp['shared_rows'] == split['step_1based'] and a[i] == split['reference_id']
          == split['previous_argmax'] and b[i] == split['actual_id'], 'Split mismatch')
    check(a[i] in edited or b[i] in edited, 'No changed score at divergence')
    old, new = split['score_previous_minus_new']
    check(math.isfinite(old) and math.isfinite(new) and old >= 0 >= new, 'Wrong winner advantage')


def compare_reference(pred, ideal, row, desired, pieces):
    a, b = pred['stored_winners'], row['token_ids']
    n = len(desired)
    check(len(a) == len(pred['stored_desired_margin']) == len(ideal) == n, 'Prediction length')
    check(all(x in pieces and math.isfinite(gap) and (gap > 0) == (x == y)
              for x, y, gap in zip(a, desired, pred['stored_desired_margin'])), 'Predicted path')
    i = v.first_difference(b, desired)
    equal(i, pred['first_free_error'], 'Free error step')
    common = n if i is None else i+1
    check(common == pred['shared_inputs'] <= len(b), 'Real inputs only')
    if i is None:
        check(b == desired and pred['actual_margin_at_error'] is None, 'Unexpected end')
    else:
        check(pred['actual_margin_at_error'] <= 0, 'Wrong observed margin')
    for x, y, label in [(ideal, a, 'f64_vs_stored'), (ideal, b[:common], 'f64_vs_native'),
                        (a, b[:common], 'stored_vs_native')]:
        equal([i for i, (left, right) in enumerate(zip(x, y)) if left != right],
              pred[label + '_disagreements'], label)
    return dict(reference_states=n, common_to_real_generation=common,
                stored_native_top1_differences=len(pred['stored_vs_native_disagreements']),
                ideal_native_top1_differences=len(pred['f64_vs_native_disagreements']),
                rounding_top1_differences=len(pred['f64_vs_stored_disagreements']),
                stored_predicts_exact=int(a == desired), ideal_predicts_exact=int(ideal == desired),
                observed_exact=int(b == desired))


def grade(key, item, row, pieces):
    reply = row['token_ids']
    ended = row['stop'] == 'eog'
    check(row['id'] == key and 0 < len(reply) <= 64 and v.END not in reply[:-1]
          and (reply[-1] == v.END) == ended
          and (ended or (row['stop'] == 'token_limit' and len(reply) == 64)), 'Reply limits')
    content = b''.join(pieces[i] for i in reply if i != v.END)
    check(content.hex() == row['completion_hex'] and content.decode('utf-8', 'replace') == row['completion'],
          'Program text')
    equal(row['assessment'], score.grade(item, row['completion'], ended), 'Re-scored program')
    equal(row['exact_reference_with_eog'], ended and reply == item['desired_token_ids_including_EOS']
          and content == item['reference'].encode(), 'Exact completion')
    n = len(item['prompt_token_ids'])
    equal(row['work'], dict(forward_input_tokens=n+len(reply)-1,
                            decode_calls=math.ceil(n/64)+len(reply)-1), 'Generation work')


def fold(name, variants, docs, plan, index):
    refs = {group: HERE / group / (name + '.json') for group in ('native', 'free', 'predictions')}
    links = {k: digest(p) for k, p in refs.items()}
    auth, report, pred = [read(refs[k], links[k]) for k in ('native', 'free', 'predictions')]
    fit = docs['solutions']['arms'][name]
    passed = native(name, fit, auth, plan['model_sha256'])
    arm = name.split('_on_')[0]
    ideal = 'placebo_0' if arm == 'placebo' else arm
    expected = [k for k, x in variants.items() if x['half'] != name[-1]]
    equal(expected, plan['groups'][name], 'Prespecified cohort')
    equal([r['id'] for r in report['rows']], expected, 'Free sample coverage')
    check(len(expected) == 40 and not set(expected).intersection(fit['training_ids'])
          and report['attempted'] == report['completed'] == 40
          and report['plan_sha256'] == digest(HERE / 'free-plan.json')
          and report['model_sha256'] == pred['model_sha256'] == passed['sha256']
          and report['arm'] == pred['arm'] == name and not report['exploratory']
          and pred['admission_sha256'] == links['native'] and pred['free_sha256'] == links['free']
          and set(pred['variants']) == set(expected), 'State or model mismatch')
    equal(report['edited_ids'], fit['active_ids'], 'Actual edits')
    check(set(report['output_sha256']) == {k+ext for k in expected
          for ext in ('.log', '.jsonl', '.jsonl.logits.bin')}, 'Result inventory')
    tokens = index['observed_pieces_hex']
    extra = pred['additional_tokens_hex']
    check(not set(tokens).intersection(extra), 'Ambiguous token map')
    pieces = {int(k): bytes.fromhex(h) for k, h in {**tokens, **extra}.items()}
    reference = {r['id']: r for r in docs['free/base']['rows']}
    counts = Counter()
    for r in report['rows']:
        key = r['id']
        item = variants[key]
        y = item['desired_token_ids_including_EOS']
        grade(key, item, r, pieces)
        compare_free(reference[key], r, report['edited_ids'])
        ideal_path = docs['paths']['variants'][key]['arms'][ideal]['winners']
        counts.update(compare_reference(pred['variants'][key], ideal_path, r, y, pieces))
    equal(score.totals(report['rows']), report['totals'], 'Single-fold totals')
    equal(dict(counts), pred['totals'], 'Prediction counts')
    check(report['common_input_rows'] == sum(r['comparison']['shared_rows'] for r in report['rows'])
          and report['unedited_words_different'] == 0, 'Shared logits')
    check(pred['max_edited_error'] == max(r['max_edited_error'] for r in pred['variants'].values()),
          'Prediction error')
    return dict(validation=passed, files_sha256=links, predictions=dict(counts),
                prediction_error=pred['max_edited_error']), report['rows']


def assess(items, rows):
    indexed = {r['id']: r for r in rows}
    pairs = [(r, indexed[items[k]['pair_id']]) for k, r in indexed.items() if items[k]['role'] == 'target']
    ok = [k for k, r in indexed.items() if r['assessment']['all_pass_and_eog']]
    by_rule = Counter(items[k]['rule'] for k in ok)
    rulings = {rule: by_rule[rule] for rule in sorted({x['rule'] for x in items.values()})}
    grid = wider.evaluate_saved(items, rows)
    rejected = {key: grid['rows'][key]['first_failure'] for key in ok if grid['rows'][key]['failed']}
    return dict(**score.totals(rows), complete_by_rule=rulings,
                complete_pairs=sum(all(x['assessment']['all_pass_and_eog'] for x in pair) for pair in pairs),
                reference_pairs=sum(all(x['exact_reference_with_eog'] for x in pair) for pair in pairs),
                status=dict(Counter(r['assessment']['status'] for r in rows)),
                extended=grid['totals'], counterexamples=rejected)


def changes(baseline, rows):
    base = {r['id']: r for r in baseline}
    delta = Counter(example_gains=0, example_losses=0, unchanged_pass=0, unchanged_fail=0, unknown=0)
    gains, losses = [], []
    for r in rows:
        key = r['id']
        a, b = base[key]['assessment'], r['assessment']
        if a['all_pass_and_eog'] and not b['all_pass_and_eog']:
            losses.append(key)
        if b['all_pass_and_eog'] and not a['all_pass_and_eog']:
            gains.append(key)
        for x, y in zip(a['flags'], b['flags'], strict=True):
            if 'unknown' in (x, y):
                delta['unknown'] += 1
            elif x == y:
                delta['unchanged_' + x] += 1
            else:
                delta['example_gains' if y == 'pass' else 'example_losses'] += 1
    splits = [r['comparison']['split'] for r in rows if r['comparison']['split'] is not None]
    return dict(**delta, complete_gains=sorted(gains), complete_losses=sorted(losses),
                changed_sequences=len(splits), first_token_changes=sum(s['step_1based'] == 1 for s in splits),
                shared_inputs=sum(r['comparison']['shared_rows'] for r in rows))


def compute(arm):
    _, variants, docs, plan, index = v.inputs()
    receipts, covered, rows, counts = {}, set(), [], Counter()
    for half in 'AB':
        name = arm + '_on_' + half
        info, batch = fold(name, variants, docs, plan, index)
        receipts[name] = info
        counts.update(info['predictions'])
        check(not covered.intersection(r['id'] for r in batch), 'Repeated held-out sample')
        covered.update(r['id'] for r in batch)
        rows.extend(batch)
    check(covered == set(variants), 'Incomplete pooled cohort')
    base = docs['free/base']['rows']
    return dict(arm=arm, folds=receipts, predictions=dict(counts), base=assess(variants, base),
                edited=assess(variants, rows), changes=changes(base, rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('edit_TC', 'edit_T', 'placebo'))
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    result = compute(args.arm)
    if args.json:
        print(json.dumps(result, indent=1, allow_nan=False))
    else:
        equal(result, read(HERE / 'candidates' / (args.arm + '.json')), 'Pooled result')
        print(args.arm, result['changes'])
