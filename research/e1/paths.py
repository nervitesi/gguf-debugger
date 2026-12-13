"""Independent, read-only path diagnostics for E1. No fitting or native inference."""
from collections import Counter

import numpy as np

from gguf_debugger.reader import GGUF

from . import common as c


def output_weight():
    with GGUF(c.BASE) as model:
        info = model.tensor('output.weight')
        c.require(info['dimensions'] == [c.WIDTH, c.VOCAB] and info['type'] == 'F16', 'Head layout')
        offset = info['file_offset']
    return np.memmap(c.BASE, offset=offset, mode='r', dtype='<f2',
                     shape=(c.VOCAB, c.WIDTH)).astype(np.float64)


def describe(scores, desired, fork, rival, previous=None):
    """Enumerate all vocabulary columns including the true next-best non-target."""
    i = np.arange(len(desired))
    best = scores.argmax(axis=1)
    target = scores[i, desired].copy()
    contrast = None if fork is None else float(target[fork] - scores[fork, rival])
    scores[i, desired] = -np.inf
    competitor = scores.argmax(axis=1)
    gap = target - scores[i, competitor]
    scores[i, desired] = target
    wrong = np.flatnonzero(best != desired)
    first = int(wrong[0]) if len(wrong) else None
    status = dict(winners=best.tolist(), rivals=competitor.tolist(), desired_margin=gap.tolist(),
                  first_error=first, fork_own_minus_partner=contrast)
    if previous is not None:
        status['first_changed_winner'] = next((k for k, (x, y) in enumerate(zip(best, previous))
                                               if x != y), None)
    return status


def compare_registered(report, arm, current, fork):
    full = current['first_error'] is None
    if arm == 'placebo_0':
        c.exact(report['reference_path_greedy']['placebo'][0], full, 'Placebo correctness')
        return
    c.exact(report['reference_path_greedy'][arm], full, arm + ' full path')
    c.exact(report['first_wrong_frame'][arm], current['first_error'], arm + ' first failure')
    if fork is not None:
        c.exact(report['fork_correct'][arm], current['desired_margin'][fork] > 0,
                arm + ' fork decision')


def diagnostics():
    registered = c.verify_primary()
    weights = output_weight()
    metadata = {v['id']: v for v in c.variants()}
    tables = {name: c.open_table(name) for name in c.COUNTS}
    snapshots = c.read(c.HERE / 'captures.json')['output_sha256']
    count = different = 0
    worst = 0.
    records = {}
    for key, v in metadata.items():
        desired = v['desired_token_ids_including_EOS']
        partner = metadata.get(v['pair_id'])
        if partner:
            other = partner['desired_token_ids_including_EOS']
            fork = next(i for i, (x, y) in enumerate(zip(desired, other)) if x != y)
            c.exact(fork, v['pair_fork_index'], 'Pair branch point')
            rival = other[fork]
        else:
            fork = rival = None
        row = dict(fork=fork, alternative_id=rival, arms={})
        for mode, arm in (('plain', 'base'), ('in_context', 'in_context')):
            path = c.PRIMARY / f'{key}-{mode}.jsonl'
            for ext in ('', '.data.bin', '.logits.bin'):
                c.require(c.sha(str(path) + ext) == snapshots[path.name + ext], 'Trace digest')
            _, _, z, hidden = c.read_trace(path)
            h = hidden.astype(float)
            scores = h @ weights.T
            count += scores.size
            worst = max(worst, float(np.max(np.abs(scores - z))))
            different += int(np.sum(np.argmax(scores, axis=1) != np.argmax(z, axis=1)))
            row['arms'][arm] = describe(scores, desired, fork, rival)
            if arm == 'base':
                half = 'A' if v['half'] == 'B' else 'B'
                for named in ('edit_TC', 'edit_T', 'placebo_0'):
                    source = 'placebo' if named == 'placebo_0' else named
                    table = tables[source + '_on_' + half]
                    ids = table['row_ids']
                    original = scores[:, ids].copy()
                    # Recompute the altered scores by multiplying by the entire
                    # adjusted F64 row instead of adding a cached logit shift.
                    scores[:, ids] = h @ (weights[ids] + table['delta'].T).T
                    row['arms'][named] = describe(scores, desired, fork, rival,
                                                 row['arms']['base']['winners'])
                    scores[:, ids] = original
        for arm, reply in row['arms'].items():
            compare_registered(registered['variants'][key], arm, reply, fork)
        records[key] = row
    c.require(count == 2168 * c.VOCAB, 'Missing states')
    c.verify_primary()
    return dict(primary_analysis_sha256=c.ANALYSIS_SHA, full_logits_recomputed=count,
                max_absolute_native_error=worst, different_native_top1=different,
                all_registered_decisions_match=True, variants=records)


def pairs_by_arm(data, variants):
    """Decompose gaps at and before the fork. Never score a post-fork prompt as a shared input."""
    result = {}
    for v in variants:
        if v['role'] != 'target':
            continue
        a, b = [data['variants'][k] for k in (v['id'], v['pair_id'])]
        i = a['fork']
        for arm, left in a['arms'].items():
            right = b['arms'][arm]
            key = v['family'] + '/' + arm
            bucket = result.setdefault(key, Counter())
            before = all(r['first_error'] is None or r['first_error'] >= i for r in (left, right))
            both = all(r['desired_margin'][i] > 0 for r in (left, right))
            bucket.update(pairs=1, both_prefer_own_over_partner=int(all(
                r['fork_own_minus_partner'] > 0 for r in (left, right))),
                both_fork_winners=int(both), both_reach_fork=int(before),
                both_through_fork=int(before and both),
                both_complete=int(all(r['first_error'] is None for r in (left, right))))
    return result


if __name__ == '__main__':
    data = diagnostics()
    data['paired_summary'] = pairs_by_arm(data, c.variants())
    c.write_new(c.WORK / 'paths.json', data)
    print({k: v for k, v in data.items() if k not in ('variants', 'paired_summary')})
    for key, stats in data['paired_summary'].items():
        print(key, dict(stats))
