"""V151 cell selection for the six E1 tables. Does not change the original MCP profile."""
import argparse
import sys
import time

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp

from gguf_debugger.constrained_f16_rounding import bracket
from gguf_debugger.constrained_f16_rounding_guarded import STORED_DRIFT_CAP, NATIVE_DRIFT_CAP
from gguf_debugger.constrained_f16_rounding_receipt import requested_options

from . import common as c


SOLUTIONS_SHA = '1249dbef42aa3dddb00da3cb2e05d62c107eac1cb334a6cb1f684895d40e67d2'
OUT = c.WORK / 'rounding'
PLAN = c.HERE / 'rounding-plan.json'
SOURCES = ['research/e1/' + x for x in ('common.py', 'recover.py', 'rounding.py', 'secondary.md')]
SOURCES += ['gguf_debugger/constrained_f16_rounding' + suffix + '.py'
            for suffix in ('', '_guarded', '_receipt')]
SOURCES += ['tests/test_e1_rounding.py']


def inputs(t, j):
    def rest(selected, other):
        return np.maximum(other, np.delete(selected, j, axis=1).max(axis=1))
    row = int(t['row_ids'][j])
    return dict(activations=t['H'], original_row=t['old'][j], ideal_row=t['old'][j] + t['delta'][:, j],
                protected=t['labels'] != row,
                base_margin=t['selected'][:, j] - rest(t['selected'], t['other']),
                native_target=t['native'][:, j], native_best_other=rest(t['native'], t['native_other']),
                native_winner=t['winner'], row_id=row)


def row_plan(*, activations, original_row, ideal_row, protected, base_margin, native_target,
             native_best_other, native_winner, row_id, placebo):
    """Same scaled binary problem as V151. The null arm protects all source positions."""
    h, old, ideal = activations, original_row, ideal_row
    mask, margin = protected, base_margin
    target, other, ids = native_target, native_best_other, native_winner
    c.require(h.ndim == 2 and 2 <= h.shape[0] <= 765 and 1 <= h.shape[1] <= c.WIDTH, 'Geometry')
    count, width = h.shape
    c.require(all(u.shape == (count,) for u in (target, other, ids, mask, margin))
              and old.shape == ideal.shape == (width,), 'Vector shapes')
    c.require(mask.dtype == np.bool_ and mask.any() and bool(mask.all()) == placebo, 'Wrong roles')
    c.require(type(row_id) is int and 0 <= row_id < c.VOCAB
              and ids.dtype.kind in 'iu' and np.all((0 <= ids) & (ids < c.VOCAB)), 'IDs')
    c.require(all(np.isfinite(v).all() and np.max(np.abs(v)) <= 1e12
                  for v in (h, target, other, old, ideal, margin)), 'Numerical range')
    c.require(np.max(abs(old)) <= 65504 and np.array_equal(old, old.astype('<f2')), 'Source F16')
    lo, hi, near = bracket(ideal)
    step = hi.astype(float) - lo.astype(float)
    norm_bound = np.linalg.norm(ideal - old) + np.linalg.norm(np.maximum(
        abs(lo.astype(float) - ideal), abs(hi.astype(float) - ideal)))
    c.require(norm_bound <= 10., 'F16 box norm bound')
    base = h @ (lo.astype(float) - old)
    lower = np.where(mask, -STORED_DRIFT_CAP, 1. - margin)
    upper = np.where(mask, STORED_DRIFT_CAP, np.inf)
    lower = np.where(mask & (ids == row_id), np.maximum(lower, other - target + 1e-6), lower)
    upper = np.where(mask & (ids != row_id), np.minimum(upper, other - target - 1e-6), upper)
    nearest_high = (near == hi) & (step > 0)
    cost = np.where(nearest_high, -1., 1.)
    cost[step == 0] = 0.
    options = requested_options()
    start = time.perf_counter()
    result = milp(cost, integrality=np.ones(width), bounds=Bounds(np.zeros(width), (step > 0).astype(float)),
                  constraints=LinearConstraint(1000.*h*step[None, :], 1000.*(lower-base), 1000.*(upper-base)),
                  options=options.copy())
    meta = dict(row_id=row_id, protected=int(mask.sum()), targets=int((~mask).sum()),
                seconds=time.perf_counter()-start, status=int(result.status), message=str(result.message),
                feasible=False, norm_box_upper_bound=float(norm_bound))
    for key in ('mip_gap', 'mip_node_count', 'mip_dual_bound', 'fun'):
        value = getattr(result, key, None)
        meta[key] = float(value) if value is not None and np.isfinite(value) else None
    x = result.x
    if (result.status not in (0, 1) or x is None or x.shape != (width,) or not np.isfinite(x).all()
            or np.max(abs(x - np.rint(x))) > 1e-6 or np.min(x) < -1e-6 or np.max(x) > 1 + 1e-6):
        return meta, None
    bits = np.rint(x).astype(bool)
    if bits[step == 0].any():
        return meta, None
    stored = np.where(bits, hi, lo).astype('<f2')
    delta = stored.astype(float) - old
    effect = h @ delta
    win = (target + effect)[mask]
    preserve = np.where(ids[mask] == row_id, win > other[mask], win < other[mask])
    drift = float(np.max(abs(effect[mask])))
    gap = None if placebo else float(np.min((margin + effect)[~mask]))
    ok = bool(np.isfinite(stored).all() and np.linalg.norm(delta) <= 10. and drift <= STORED_DRIFT_CAP
              and (placebo or gap >= 1.) and preserve.all())
    meta.update(feasible=ok, drift=drift, minimum_margin=gap, winners_preserved=bool(preserve.all()),
                stored_norm=float(np.linalg.norm(delta)), flips=int(np.sum(stored.view('<u2') != near.view('<u2'))),
                stored_sha256=c.array_sha(stored), bit_sha256=c.array_sha(bits))
    return meta, stored if ok else None


def joint(t, stored):
    """Check all rows together, including competitors and unchanged coordinates."""
    ids, lab, old = t['row_ids'], t['labels'], t['old']
    c.require(stored.dtype == np.dtype('<f2') and stored.shape == old.shape
              and np.isfinite(stored).all(), 'Not a valid F16 candidate')
    c.require(stored[~t['active']].tobytes() == old[~t['active']].astype('<f2').tobytes(), 'Inactive change')
    for j in np.flatnonzero(t['active']):
        lo, hi, _ = bracket(old[j] + t['delta'][:, j])
        values = stored[j].view('<u2')
        c.require(np.all((values == lo.view('<u2')) | (values == hi.view('<u2'))), 'F16 cell mismatch')
    delta = stored.astype(float) - old
    effects = t['H'] @ delta.T
    drift = float(np.max(abs(effects[lab[:, None] != ids[None, :]])))
    norm = float(np.linalg.norm(delta, axis=1).max())
    native, nominal = t['native'] + effects, t['selected'] + effects
    winners, gaps, predicted = [], [], []
    for i, label in enumerate(lab):
        candidates = [(float(t['native_other'][i]), int(t['other_id'][i]))]
        candidates.extend(zip(native[i].tolist(), ids.tolist()))
        winners.append(min(candidates, key=lambda p: (-p[0], p[1]))[1])
        if label != -1:
            j = int(np.searchsorted(ids, label))
            for scores, other, dst in ((native, t['native_other'], predicted), (nominal, t['other'], gaps)):
                dst.append(float(scores[i, j] - max(other[i], np.max(scores[i, ids != label]))))
    expected = np.where(lab == -1, t['winner'], lab)
    bad = np.flatnonzero(winners != expected)
    ok = bool(drift <= STORED_DRIFT_CAP and norm <= 10 and not len(bad)
              and (not gaps or min(gaps) >= 1. and min(predicted) >= 1.))
    return dict(passed=ok, maximum_cross_drift=drift, maximum_norm=norm,
                minimum_margin=min(gaps, default=None), minimum_predicted_margin=min(predicted, default=None),
                incorrect_winners=bad.tolist(), protected=int(np.sum(lab == -1)), targets=len(gaps))


def verify_inputs():
    c.verify_primary()
    c.require(c.sha(c.HERE / 'solutions.json') == SOLUTIONS_SHA, 'Solutions changed')
    c.verify_code(c.read(c.HERE / 'solutions.json')['code_sha256'])
    for name, (n, active) in c.COUNTS.items():
        t = c.open_table(name)
        c.require(t['H'].shape == (n, c.WIDTH) and t['active'].sum() == active
                  and t['H'].dtype == np.float64 and np.all(np.diff(t['row_ids']) > 0),
                  'Unexpected F64 table')
        c.require((t['labels'][:277] == -1).all(), 'Missing protected positions')
        placebo = name.startswith('placebo')
        for j in np.flatnonzero(t['active']):
            mask = inputs(t, j)['protected']
            c.require(bool(mask.all()) == placebo, 'Wrong protection mask')


def plan():
    return dict(method='E1 bounded 896-column V151 rounding extension',
                primary_sha256=c.PRIMARY_SHA, solutions_sha256=SOLUTIONS_SHA,
                order=list(c.COUNTS), rows=sum(n for _, n in c.COUNTS.values()),
                options=requested_options(), native_limit=NATIVE_DRIFT_CAP, stored_limit=STORED_DRIFT_CAP,
                python=sys.version.split()[0], scipy=scipy.__version__, numpy=np.__version__,
                code_sha256=c.code_receipt(SOURCES))


def run():
    verify_inputs()
    c.exact(c.read(PLAN), plan(), 'Unregistered rounding configuration')
    OUT.mkdir(parents=True, exist_ok=False)
    c.write_new(OUT / 'attempt.json', {'plan_sha256': c.sha(PLAN)})
    done = 0
    for name in c.COUNTS:
        output = OUT / name
        output.mkdir()
        t = c.open_table(name)
        stored = t['old'].astype('<f2')
        rows = []
        for j in np.flatnonzero(t['active']):
            arg = inputs(t, j)
            row, values = row_plan(**arg, placebo=name.startswith('placebo'))
            rows.append(row)
            if values is not None:
                stored[j] = values
            c.write_new(output / ('row-' + str(row['row_id']) + '.json'), row)
            done += 1
            print(f"{done:03d}/145 {name} row={row['row_id']} status={row['status']} "
                  f"feasible={row['feasible']} seconds={row['seconds']:.3f}", flush=True)
        passed = all(r['feasible'] for r in rows)
        result = joint(t, stored) if passed else None
        report = dict(arm=name, rows=rows, joint=result, eligible=bool(result and result['passed']),
                      plan_sha256=c.sha(PLAN), source_sha256=c.sha(c.WORK / 'f64' / (name + '.npz')))
        if report['eligible']:
            with (output / 'stored.npy').open('xb') as f:
                np.save(f, stored, allow_pickle=False)
            report['stored_sha256'] = c.sha(output / 'stored.npy')
        c.write_new(output / 'report.json', report)
        print(name, 'eligible', report['eligible'], flush=True)
    verify_inputs()
    c.exact(c.read(PLAN), plan(), 'Configuration changed')
    c.require(done == plan()['rows'], 'Missing row attempts')
    c.write_new(OUT / 'completion.json', dict(attempt_sha256=c.sha(OUT / 'attempt.json'), rows=done,
                reports={name: c.sha(OUT / name / 'report.json') for name in c.COUNTS}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'run'])
    if parser.parse_args().stage == 'freeze':
        verify_inputs()
        c.write_new(PLAN, plan())
        print('Frozen before any E1 F16 solve:', c.sha(PLAN))
    else:
        run()
