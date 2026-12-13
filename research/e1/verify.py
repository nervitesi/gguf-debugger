"""Reconcile E1 public results from individual paths and recorded token bytes. Standard library only."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from . import check_functions as functions, score


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIMARY = '522077a1b213e8113aa1ce04dc5003c458213654b302a83739dbd41560ef9a86'
INDEX = '7fbdea160d264eff37a6df51dcf4e308624b7ae871a2bac6ee6bc18a7182ccfb'
ARMS = ('base', 'edit_TC', 'edit_T', 'in_context')
END = 151645


def check(valid, task):
    if not valid:
        raise ValueError(task)


def canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':'))


def equal(left, right, task):
    check(canonical(left) == canonical(right), task)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        check(hashlib.sha256(raw).hexdigest() == expected, str(path.name) + ' SHA-256')
    return json.loads(raw)


def inputs():
    protocol = read(REPO / 'experiments/e1-minimal-pairs-protocol-v2.json', PRIMARY)
    vs = read(REPO / protocol['variants_file'], protocol['variants_sha256'])['variants']
    read(REPO / protocol['preparation_file'], protocol['preparation_sha256'])
    variants = {v['id']: v for v in vs}
    check(len(variants) == len(vs) == 80, 'Variant coverage')
    data = read(HERE / 'decisions.json', INDEX)
    docs = {k: read(HERE / (k + '.json'), h) for k, h in data['inputs_sha256'].items()}
    free = read(HERE / 'free-plan.json', 'c863a81e5991092eb1605752a784b05a2d1e281e8910d5332a62636f4f73eaae')
    for plan in [protocol, free, docs['solutions']]:
        for name, h in plan['code_sha256'].items():
            check(digest(REPO / name) == h, name + ' binding')
    audit = read(HERE / 'audit.json', '10330a30ac3de158f5ec2e403db144b73d828af8511c76969afd8ff9a092c9b5')
    freeze = read(HERE / 'freeze.json', 'd1782c690236c75f38e3dffe91abd22d3a0725a35f9ffea7d35bbe565b6af84a')
    checkpoint = read(HERE / 'checkpoint-080.json')
    captures = docs['captures']
    owners = dict(protocol=PRIMARY, freeze=freeze['freeze_sha256'],
                  attempt=captures['attempt_sha256'], results=captures['lab_results_sha256'])
    equal(audit['receipt_sha256'], owners, 'Lab receipt links')
    for name in ('protocol', 'freeze', 'attempt'):
        check(captures[name + '_sha256'] == checkpoint[name + '_sha256'] == owners[name], name)
    check(freeze['protocol_sha256'] == docs['analysis']['protocol_sha256'] == free['primary_sha256'] == PRIMARY
          and free['model_sha256'] == freeze['base_model_sha256'] == protocol['base_model_sha256']
          and free['captures_sha256'] == data['inputs_sha256']['captures']
          and docs['analysis']['capture_audit']['sha256'] == audit['lab_audit_sha256']
          and free['primary_analysis_sha256'] == docs['paths']['primary_analysis_sha256']
          == docs['solutions']['primary_analysis_sha256'] == data['inputs_sha256']['analysis'], 'Stage linkage')
    expected = []
    for v in vs:
        for mode in ('plain', 'in_context'):
            stem = v['id'] + '-' + mode
            expected.extend([stem + ext for ext in ('.jsonl', '.log', '.jsonl.data.bin', '.jsonl.logits.bin')])
            expected.append('captures/' + stem + '.npz')
    files = captures['output_sha256']
    check(set(expected) == files.keys() and len(files) == 800, 'Trace inventory')
    prefix = {k: files[k] for k in expected[:400]}
    check(hashlib.sha256(canonical(prefix).encode()).hexdigest() == checkpoint['prefix_manifest_sha256'],
          'First 80 captures')
    frames = 2 * sum(len(v['desired_token_ids_including_EOS']) for v in vs)
    check(frames == audit['frames'] == 2168 and captures['native_attempted'] == captures['native_completed']
          == audit['captures'] == 160 and audit['native_inference_retries'] == 0
          and audit['raw_states_equal_to_npz'] is True and docs['paths']['different_native_top1'] == 0
          and docs['paths']['full_logits_recomputed'] == frames * 151936, 'Capture totals')
    return protocol, variants, docs, free, data


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def path_flags(vs, report, paths, pieces):
    check(set(report['variants']) == set(paths) == set(vs), 'Variant inventory')
    flags = {}
    for key, v in vs.items():
        current = report['variants'][key]
        path = paths[key]
        y = v['desired_token_ids_including_EOS']
        check(y == v['in_context_desired_token_ids_including_EOS'] and y[-1] == END
              and b''.join(pieces[x] for x in y[:-1]) == v['reference'].encode(), key + ' reference')
        for label in ('family', 'half', 'role', 'rule'):
            equal(current[label], v[label], key + ' ' + label)
        check({v['half'], current['evaluated_by_fit_on']} == {'A', 'B'}, key + ' fold')
        if v['pair_id']:
            other = vs[v['pair_id']]['desired_token_ids_including_EOS']
            i = first_difference(y, other)
            check(i is not None and i == v['pair_fork_index'] == path['fork']
                  and path['alternative_id'] == other[i], key + ' fork')
        else:
            check(path['fork'] is None and v['rule'] == 'ceil', key + ' extra control')
        win = current['reference_path_greedy']
        check(len(win['placebo']) == 5 and all(type(b) is bool for b in win['placebo']), 'Placebo coverage')
        outcomes = dict(placebo=win['placebo'])
        equal(sorted(path['arms']), sorted((*ARMS, 'placebo_0')), key + ' arms')
        for arm, row in path['arms'].items():
            z = row['winners']
            for want, actual, rival, gap in zip(y, z, row['rivals'], row['desired_margin'], strict=True):
                check(actual in pieces and rival in pieces and math.isfinite(gap)
                      and want != rival and actual == (want if gap > 0 else rival), key + ' winner')
            wrong = first_difference(y, z)
            equal(wrong, row['first_error'], key + ' first error')
            if arm == 'placebo_0':
                equal(wrong is None, win['placebo'][0], key + ' placebo')
            else:
                outcomes[arm] = wrong is None
                equal(wrong, current['first_wrong_frame'][arm], key + ' error step')
                fork = path['fork']
                equal(None if fork is None else y[fork] == z[fork], current['fork_correct'][arm],
                      key + ' fork accuracy')
        equal(outcomes, win, key + ' path status')
        flags[key] = outcomes
    return flags


def pair_record(v, target, control):
    rec = dict(target=v['id'], control=v['pair_id'], family=v['family'], name_set=v['name_set'],
               base_control=control['base'])
    rec.update({k: target[k] and control[k] for k in ARMS})
    for k in ('edit_T', 'edit_TC'):
        rec[k + '_fixed_target'] = target[k] and not target['base']
        rec[k + '_broke_control'] = control['base'] and not control[k]
    pl = [x and y for x, y in zip(target['placebo'], control['placebo'], strict=True)]
    return dict(**rec, placebo_per_seed=pl, placebo_any_seed=any(pl))


def paired(pairs, reference, grouped=False):
    net = Counter()
    for i, row in enumerate(pairs):
        key = (row['family'], row['name_set']) if grouped else i
        net[key] += int(row['edit_TC']) - int(row[reference])
    b, c = sum(x > 0 for x in net.values()), sum(x < 0 for x in net.values())
    p = sum(math.comb(b+c, i) for i in range(b, b+c+1)) / 2**(b+c)
    return dict(b=b, c=c, ties=len(net) - b - c, p_value_one_sided=p)


def decisions(vs, flags, report, constants):
    pairs = [pair_record(v, flags[k], flags[v['pair_id']]) for k, v in vs.items() if v['role'] == 'target']
    groups = Counter((p['family'], p['name_set']) for p in pairs)
    equal(sorted(report['pairs'], key=lambda p: p['target']), sorted(pairs, key=lambda p: p['target']), 'Pairs')
    check(groups == {(f, i): 2 for f in 'DT' for i in range(8)}, 'Missing group')
    ceil = [flags[k] for k, v in vs.items() if v['rule'] == 'ceil' and flags[k]['base']]
    results = {}
    for arm in ('edit_TC', 'edit_T'):
        keep = [p for p in pairs if p['base_control']]
        lost = [p['control'] for p in keep if p[arm + '_broke_control']]
        fixed = [p['target'] for p in pairs if p[arm + '_fixed_target']]
        count = sum(not x[arm] for x in ceil)
        equal(report['ceil_controls'][arm], dict(eligible=len(ceil), broken=count, unobserved=0), 'Ceil')
        results[arm] = dict(controls_at_risk=len(keep), broken=lost, fixed=fixed, ceil_at_risk=len(ceil),
                            ceil_lost=count, break_rate=len(lost)/len(keep) if keep else None)
    tests = {k: paired(pairs, k) for k in ('base', 'placebo_any_seed', 'in_context')}
    grouped = {k: paired(pairs, k, True) for k in ('base', 'placebo_any_seed')}
    tc = results['edit_TC']
    relevant = [tests['base'], tests['placebo_any_seed'], *grouped.values()]
    check(all(fit['accepted'] is True and all(fit['gates'].values()) for fit in report['fits'].values())
          and len(report['fits']) == 4, 'Incomplete fits')
    verdict = 'inconclusive'
    if tc['ceil_lost'] or (tc['break_rate'] or 0.) > constants['max_break_rate']:
        verdict = 'control_regression'
    elif tc['controls_at_risk'] and all(t['p_value_one_sided'] < constants['alpha'] for t in relevant):
        verdict = 'rule_evidence'
    family = {f: {k: sum(p[k] for p in pairs if p['family'] == f) for k in (*ARMS, 'placebo_any_seed')}
              for f in 'DT'}
    r = report['verdict']
    for name, value in [('verdict', verdict), ('vs_base', tests['base']), ('vs_placebo', tests['placebo_any_seed']),
                        ('vs_in_context', tests['in_context']), ('by_name_set', grouped),
                        ('family_consistency', family), ('break_rate', tc['break_rate']),
                        ('edit_T_break_rate', results['edit_T']['break_rate']), ('pairs_evaluated', len(pairs)),
                        ('edit_TC_targets_fixed', len(tc['fixed'])), ('edit_TC_controls_broken_among_fixed',
                         sum(p['edit_TC_broke_control'] and p['edit_TC_fixed_target'] for p in pairs))]:
        equal(r[name], value, name)
    for arm, stats in results.items():
        equal(r[arm + '_controls_eligible'], stats['controls_at_risk'], 'Denominator')
        equal(r[arm + '_controls_broken'], len(stats['broken']), 'Losses')
    seed_tests = [dict(seed=i, **paired([dict(p, alt=p['placebo_per_seed'][i]) for p in pairs], 'alt'))
                  for i in range(5)]
    equal(r['secondary_per_seed_mcnemar'], seed_tests, 'Random seeds')
    return dict(verdict=verdict, ends={k: sum(f[k] for f in flags.values()) for k in ARMS},
                pairs={k: sum(p[k] for p in pairs) for k in (*ARMS, 'placebo_any_seed')},
                family=family, changes=results, paired=tests, by_name_set=grouped)


def branches(vs, paths):
    result = {}
    for key, v in vs.items():
        if v['role'] != 'target':
            continue
        a, b = paths[key], paths[v['pair_id']]
        i = a['fork']
        for arm in a['arms']:
            both = a['arms'][arm], b['arms'][arm]
            reach = all(r['first_error'] is None or r['first_error'] >= i for r in both)
            won = all(r['desired_margin'][i] > 0 for r in both)
            bucket = result.setdefault(v['family'] + '/' + arm, Counter())
            bucket.update(pairs=1, both_prefer_own_over_partner=int(all(r['fork_own_minus_partner'] > 0
                                                                        for r in both)),
                          both_reach_fork=int(reach), both_fork_winners=int(won),
                          both_through_fork=int(reach and won),
                          both_complete=int(all(r['first_error'] is None for r in both)))
    return result


def explain(flags, paths, data):
    lost = {k for k, w in flags.items() if w['base'] and not w['edit_TC']}
    check(lost == set(data['lost']), 'Lost path inventory')
    for key, e in data['lost'].items():
        src = data['groups'][e['group']]['sources']
        path = paths[key]['arms']
        i = path['edit_TC']['first_error']
        check(i == e['step'] and e['winner'] == path['edit_TC']['winners'][i]
              and e['desired'] == path['base']['winners'][i] and e['desired_unchanged'] is True, 'Lost step')
        amounts = e['signed_by_source']
        check(len(src) == len(amounts) and abs(math.fsum(amounts) - e['shift']) < 1e-8
              and abs(math.fsum(map(abs, amounts)) - e['source_absolute_sum']) < 1e-8
              and abs(e['before_against_winner'] - e['shift'] - e['after']) < 1e-8
              and abs(e['after'] - path['edit_TC']['desired_margin'][i]) < 1e-8
              and e['before_against_winner'] > 0 > e['after'], 'Shift accounting')
    return dict(lost=sorted(lost), winners=dict(Counter(str(row['winner']) for row in data['lost'].values())))


def evaluate_free(v, row, arm, pieces, trajectory):
    ids, stop = row['token_ids'], row['stop']
    ended = stop == 'eog'
    check(0 < len(ids) <= 64 and END not in ids[:-1] and (ids[-1] == END) == ended
          and (ended or (stop == 'token_limit' and len(ids) == 64)), 'Stop')
    body = b''.join(pieces[x] for x in ids if x != END)
    check(body.hex() == row['completion_hex'] and body.decode('utf-8', 'replace') == row['completion'],
          'Decoded bytes')
    y = v['desired_token_ids_including_EOS']
    wrong = first_difference(y, ids)
    count = len(y) if wrong is None else wrong + 1
    equal(wrong, trajectory['first_error'], 'Autonomous divergence')
    equal(ids[:count], trajectory['winners'][:count], 'Autonomous winners before divergence')
    split = None
    if wrong is not None:
        split = dict(step_1based=count, reference_id=y[wrong], previous_argmax=ids[wrong],
                     actual_id=ids[wrong], score_previous_minus_new=[0., 0.])
    equal(row['comparison'], dict(reference='forced_reference', shared_rows=count,
                                  unedited_words_different=0, split=split), 'Shared logits')
    equal(row['exact_reference_with_eog'], ended and ids == y and body == v['reference'].encode(), 'Exact')
    n = len(v['in_context_prompt_token_ids' if arm == 'in_context' else 'prompt_token_ids'])
    equal(row['work'], dict(forward_input_tokens=n+len(ids)-1, decode_calls=math.ceil(n/64)+len(ids)-1), 'Cost')
    equal(row['assessment'], score.grade(v, row['completion'], ended), 'Re-scored program')


def free_totals(vs, paths, free, batches, pieces):
    outcomes, summary = {}, {}
    for arm in ('base', 'in_context'):
        batch = batches['free/' + arm]
        rows = batch['rows']
        keys = [r['id'] for r in rows]
        equal(keys, free['groups'][arm], 'Free cohort order')
        check(set(keys) == vs.keys() and batch['completed'] == batch['attempted'] == len(keys) == 80
              and batch['arm'] == arm and batch['exploratory'] is (arm == 'in_context')
              and batch['model_sha256'] == free['model_sha256'] and not batch['edited_ids']
              and batch['plan_sha256'] == digest(HERE / 'free-plan.json'), 'Free collection metadata')
        check(set(batch['output_sha256']) == {k + ext for k in keys
              for ext in ('.log', '.jsonl', '.jsonl.logits.bin')}, 'Free inventory')
        for r in rows:
            k = r['id']
            evaluate_free(vs[k], r, arm, pieces, paths[k]['arms'][arm])
        stats = score.totals(rows)
        equal(stats, batch['totals'], 'Free totals')
        out = {r['id']: r['assessment'] for r in rows}
        outcomes[arm] = out
        shared = sum(r['comparison']['shared_rows'] for r in rows)
        check(shared == batch['common_input_rows'] and batch['unedited_words_different'] == 0, 'Shared rows')
        pairs = sum(out[k]['all_pass_and_eog'] and out[v['pair_id']]['all_pass_and_eog']
                    for k, v in vs.items() if v['role'] == 'target')
        by_rule = {rule: sum(out[k]['all_pass_and_eog'] for k, v in vs.items() if v['rule'] == rule)
                   for rule in sorted({v['rule'] for v in vs.values()})}
        summary[arm] = dict(**stats, complete_pairs=pairs, shared=shared, complete_by_rule=by_rule)
    delta = Counter(example_gains=0, example_losses=0, full_gains=0, full_losses=0)
    for k in vs:
        a, b = outcomes['base'][k], outcomes['in_context'][k]
        x, y = a['all_pass_and_eog'], b['all_pass_and_eog']
        delta.update(full_gains=y and not x, full_losses=x and not y)
        for x, y in zip(a['flags'], b['flags'], strict=True):
            check('unknown' not in (x, y), 'Unresolved example')
            delta.update(example_gains=y == 'pass' and x == 'fail', example_losses=y == 'fail' and x == 'pass')
    return dict(**summary, changes=dict(delta))


def compute():
    proto, vs, docs, free, data = inputs()
    report, paths = docs['analysis'], docs['paths']['variants']
    pieces = {int(k): bytes.fromhex(x) for k, x in data['observed_pieces_hex'].items()}
    flags = path_flags(vs, report, paths, pieces)
    primary = decisions(vs, flags, report, proto['constants'])
    forks = branches(vs, paths)
    equal(forks, docs['paths']['paired_summary'], 'Both paths reach the branch')
    shifts = explain(flags, paths, data)
    samples = free_totals(vs, paths, free, docs, pieces)
    grid = functions.compute()
    equal(grid, read(HERE / 'check_functions.json'), 'Counterexample grid')
    wider = {k: v['totals'] for k, v in grid['arms'].items()}
    return dict(primary=primary, forks=forks, losses=shifts, free=samples, extended=wider)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Print the recomputed report to stdout.')
    options = parser.parse_args()
    output = compute()
    if options.json:
        print(json.dumps(output, indent=1, allow_nan=False))
    else:
        equal(output, read(HERE / 'summary.json'), 'Published summary')
        print('E1 verified', output['primary']['verdict'], output['primary']['pairs'])
        print('E1 functional pairs', {a: output['free'][a]['complete_pairs'] for a in ('base', 'in_context')})
        print('E1 extended clean', {a: v['extended_clean'] for a, v in output['extended'].items()})
