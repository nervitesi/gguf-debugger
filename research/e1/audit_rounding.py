"""Read the E1 row receipts without solving again or exporting partial models."""
import argparse
from collections import Counter

import numpy as np

from . import common as c
from . import rounding as r


PLAN_SHA = 'a5a799b24e0a8c70fe51546f3093738266341dacaf738a6fbcf7fb3516a6ff88'


def inspect_stored(t, stored, rows):
    """Validate binary cells and joint results independently of the MILP."""
    old, ideal = t['old'], t['old'] + t['delta'].T
    c.require(stored.dtype == np.dtype('<f2') and stored.shape == old.shape and np.isfinite(stored).all(),
              'Unexpected stored matrix')
    active = np.flatnonzero(t['active'])
    for j in np.flatnonzero(~t['active']):
        c.require(stored[j].tobytes() == old[j].astype('<f2').tobytes(), 'Inactive row altered')
    for j, row in zip(active, rows, strict=True):
        x = stored[j]
        c.require(c.array_sha(x) == row['stored_sha256'], 'Stored SHA mismatch')
        # The adjacent representable number on the other side must reach
        # or straddle the ideal. No access to the optimizer's bracketing code.
        below = x.astype(float) < ideal[j]
        above = x.astype(float) > ideal[j]
        c.require(np.all(np.nextafter(x[below], np.float16(np.inf)).astype(float) >= ideal[j, below])
                  and np.all(np.nextafter(x[above], np.float16(-np.inf)).astype(float) <= ideal[j, above]),
                  'Not an adjacent F16 cell')
        c.require(c.array_sha(above) == row['bit_sha256'], 'Binary choices changed')
        flips = int(np.sum(x.view('<u2') != ideal[j].astype('<f2').view('<u2')))
        c.require(row['flips'] == flips, 'Cell flips changed')
    ids, lab = t['row_ids'], t['labels']
    delta = stored.astype(float) - old
    influence = (delta @ t['H'].T).T
    c.require(np.all(np.linalg.norm(delta, axis=1) <= 10), 'Row norm')
    keep = lab[:, None] != ids[None, :]
    c.require(np.max(abs(influence[keep])) <= .00099, 'Cross-output drift')
    # The unmodified best competitor must also be compared in both spaces.
    native = np.column_stack((t['native'] + influence, t['native_other']))
    nominal = np.column_stack((t['selected'] + influence, t['other']))
    all_ids = np.column_stack((np.broadcast_to(ids, influence.shape), t['other_id']))
    for i, y in enumerate(lab):
        best = min(all_ids[i, native[i] == native[i].max()])
        if y == -1:
            c.require(best == t['winner'][i], 'Changed protected argmax')
        else:
            c.require(best == y, 'Wrong teacher winner')
            own = all_ids[i] == y
            for z in (native, nominal):
                c.require(z[i, own].item() - z[i, ~own].max() >= 1., 'Teacher margin')


def check_receipts(report, name, table):
    c.require(report['arm'] == name and report['plan_sha256'] == PLAN_SHA, 'Wrong arm or plan')
    rows = report['rows']
    planned = table['row_ids'][table['active']].tolist()
    c.exact([row['row_id'] for row in rows], planned, 'Missing, repeated or reordered row')
    failures = []
    for row in rows:
        mask = table['labels'] != row['row_id']
        c.require(row['protected'] == int(mask.sum()) and row['targets'] == int((~mask).sum())
                  and type(row['feasible']) is bool and row['norm_box_upper_bound'] <= 10., 'Invalid roles')
        if not row['feasible']:
            failures.append(row['row_id'])
            continue
        c.require(row['status'] in (0, 1) and row['winners_preserved'] is True
                  and row['drift'] <= .00099 and row['stored_norm'] <= 10.
                  and (row['minimum_margin'] is None if mask.all() else row['minimum_margin'] >= 1.),
                  'Invalid positive row')
    if failures:
        c.require(report['joint'] is None and report['eligible'] is False
                  and 'stored_sha256' not in report, 'Partial result cannot be exported')
    else:
        c.require(type(report['joint']['passed']) is bool and report['eligible'] is report['joint']['passed'],
                  'Eligibility inconsistent with joint checks')
    return failures


def check_arm(name):
    c.require(c.sha(r.PLAN) == PLAN_SHA, 'Changed plan')
    c.exact(c.read(r.PLAN), r.plan(), 'Execution environment')
    c.exact(c.read(r.OUT / 'attempt.json'), {'plan_sha256': PLAN_SHA}, 'Attempt')
    folder = r.OUT / name
    report = c.read(folder / 'report.json')
    table = c.open_table(name)
    c.require(report['source_sha256'] == c.sha(c.WORK / 'f64' / (name + '.npz')), 'Source table changed')
    failures = check_receipts(report, name, table)
    files = {f'row-{row["row_id"]}.json': row for row in report['rows']}
    c.require({p.name for p in folder.glob('row-*.json')} == set(files), 'Extra/missing row output')
    for key, value in files.items():
        c.exact(c.read(folder / key), value, key)
    path = folder / 'stored.npy'
    if report['eligible']:
        c.require(c.sha(path) == report['stored_sha256'], 'Stored matrix hash')
        stored = np.load(path, allow_pickle=False)
        inspect_stored(table, stored, report['rows'])
        c.exact(r.joint(table, stored), report['joint'], 'Joint report')
    else:
        c.require(not path.exists(), 'Partial matrix retained')
    rows = report['rows']
    return dict(arm=name, report_sha256=c.sha(folder / 'report.json'), rows=len(rows),
                feasible=sum(row['feasible'] for row in rows), failed_ids=failures,
                solver_status_counts=dict(Counter(str(row['status']) for row in rows)),
                no_valid_solution_at_time_limit=sum(not row['feasible'] and row['status'] == 1
                                                    and 'time limit' in row['message'].lower() for row in rows),
                seconds=sum(row['seconds'] for row in rows), eligible=report['eligible'],
                stored_joint_matrix_checked=report['eligible'])


def finish():
    completion = c.read(r.OUT / 'completion.json')
    c.require(completion['attempt_sha256'] == c.sha(r.OUT / 'attempt.json'), 'Completion mismatch')
    arms = [check_arm(name) for name in c.COUNTS]
    c.exact(completion['reports'], {a['arm']: a['report_sha256'] for a in arms}, 'Completion files')
    for entry in arms:
        c.require(c.sha(c.HERE / 'rounding' / (entry['arm'] + '.json')) == entry['report_sha256'],
                  'Public report mismatch')
    count = sum(a['rows'] for a in arms)
    c.require(completion['rows'] == count == 145, 'Row count')
    result = dict(plan_sha256=PLAN_SHA, rows=count, feasible=sum(a['feasible'] for a in arms),
                  seconds=sum(a['seconds'] for a in arms), arms=arms, independent_stored_checks='eligible only',
                  eligible=[a['arm'] for a in arms if a['eligible']])
    c.write_new(r.OUT / 'audit.json', result)
    print('Rows:', count, 'feasible:', result['feasible'], 'eligible:', result['eligible'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['finish', *c.COUNTS])
    args = parser.parse_args()
    if args.stage == 'finish':
        finish()
    else:
        print(check_arm(args.stage))
