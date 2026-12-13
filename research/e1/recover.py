"""Reproduce E1's *same* coefficients for the secondary F16 study, using only training rows."""
from pathlib import Path
import tempfile

import numpy as np

from . import common as c


class TrainingHead:
    """Retain the base score table from the registered calculation."""
    def __init__(self, base):
        self.base = base

    def scan(self, states, keep_rows):
        self.table = self.base.scan(states, keep_rows)
        return self.table


def inherited(cases):
    with np.load(c.LAB / c.capture.PROTECTED_REL, allow_pickle=False) as data:
        mask = data['target_token_ids'] == -1
        h = data['result_norm'].copy()
    ids = np.flatnonzero(mask)
    out = np.empty((len(ids), c.VOCAB), dtype='<f4')
    by_id = {int(row): i for i, row in enumerate(ids)}
    for case in cases:
        _, _, z, hidden = c.read_trace(case['base_on'])
        for role in case['roles']:
            i, j = role['source_row'], role['frame']
            c.require(hidden[j].tobytes() == h[i].tobytes(), 'Mismatched inherited state')
            out[by_id.pop(i)] = z[j]
    c.require(not by_id and mask.sum() == 277, 'Missing inherited states')
    return h[mask], out


def native(values, ids):
    """Retain exactly the edited columns and the maximum outside them."""
    winners = np.argmax(values, axis=1)
    selected = values[:, ids].astype(float)
    outside = values.copy()
    outside[:, ids] = -np.inf
    other_ids = np.argmax(outside, axis=1)
    return dict(native=selected, winner=winners, other_id=other_ids,
                native_other=outside[np.arange(len(values)), other_ids].astype(float))


def recover(name, captures, protected, base, expected):
    h0, z0 = protected
    training = c.source_variants(name)
    h, labels, logits = [], [], []
    for v in training:
        states, target = captures[v['id']]
        trace = c.PRIMARY / (v['id'] + '-plain.jsonl')
        z = np.fromfile(str(trace) + '.logits.bin', '<f4').reshape(len(states), c.VOCAB)
        h.append(states)
        labels.append(target)
        logits.append(z)
    h, lab = np.vstack(h), np.concatenate(labels)
    proxy = TrainingHead(base)
    fit = c.analysis.fit_arm(proxy, h, lab, h0)
    # Use the same JSON normalization as the registered analysis. Require exact
    # identity of every reported statistic, not just agreement on acceptance.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'stats.json'
        c.analysis.save_report({k: v for k, v in fit.items() if k not in ('dW', 'Hc')}, path)
        c.exact(c.read(path), expected, name + ' registered fit')
    c.require(fit['accepted'] is True, 'Cannot round a rejected fit')
    tokens = np.array(fit['row_ids'], dtype='<i8')
    states = np.vstack([h0, h]).astype(float)
    targets = np.concatenate([np.full(len(h0), -1), lab])
    active = np.isin(tokens, fit['active_rows'])
    c.exact((len(states), int(active.sum())), c.COUNTS[name], 'planned geometry')
    c.require(np.array_equal(proxy.table['keep_ids'], tokens), 'Column order changed')
    selected = proxy.table['keep_v']
    other = np.max(np.where(np.isin(proxy.table['top_i'], tokens), -np.inf, proxy.table['top_v']), axis=1)
    before = native(z0, tokens)
    after = native(np.vstack(logits), tokens)
    measured = {k: np.concatenate([before[k], after[k]]) for k in before}
    error = max(float(np.max(abs(measured['native'] - selected))),
                float(np.max(abs(measured['native_other'] - other))))
    c.require(error <= 0.001, 'Native column reconstruction')
    table = dict(H=states, labels=targets, row_ids=tokens, active=active,
                 old=base.rows(tokens), delta=fit['dW'], selected=selected, other=other, **measured)
    # Independent equation check based on the stored target gap and all
    # non-target scores. No active column may borrow a held-out position.
    response = states @ fit['dW']
    rhs = np.zeros_like(response)
    i = np.arange(len(h0), len(states))
    j = np.searchsorted(tokens, lab)
    non_target = selected.copy()
    non_target[i, j] = -np.inf
    gaps = selected[i, j] - np.maximum(non_target[i].max(axis=1), other[i])
    rhs[i, j] = np.maximum(0., 1.1 - gaps)
    c.require(np.array_equal(active, np.any(rhs > 0, axis=0))
              and np.max(abs(response - rhs)) <= 1e-6
              and np.count_nonzero(fit['dW'][:, ~active]) == 0, 'Unmatched fitting response')
    return table, fit, error


def store_table(directory, name, table, error):
    path = directory / (name + '.npz')
    with path.open('xb') as out:
        np.savez(out, **table)
    h, delta = table['H'], table['delta']
    response = h @ delta
    shield = table['labels'][:, None] != table['row_ids'][None, :]
    c.require(np.max(abs(response[shield])) <= 1e-6, 'Ideal protected drift')
    return dict(table_sha256=c.sha(path), delta_f64_sha256=c.array_sha(delta),
                training_ids=[v['id'] for v in c.source_variants(name)],
                active_ids=table['row_ids'][table['active']].tolist(),
                states=len(h), inherited=277, target_states=int(np.sum(table['labels'] != -1)),
                max_native_column_error=error, max_ideal_protected_drift=float(np.max(abs(response[shield]))),
                max_delta_norm=float(np.max(np.linalg.norm(delta, axis=0))))


def main():
    report = c.verify_primary()
    directory = c.WORK / 'f64'
    c.require(not directory.exists(), 'Refuse overwriting secondary arrays')
    checked, variants, captures, head, recheck = c.capture.verified_data(c.PRIMARY, c.REPO, c.LAB)
    c.exact(checked, c.read(c.PRIMARY / 'audit.json'), 'Primary audit')
    c.exact(variants, c.variants(), 'Input variants')
    protected = inherited(c.protected_cases())
    directory.mkdir(parents=True, exist_ok=False)
    arms = {}
    for name in c.COUNTS:
        if name.startswith('placebo'):
            continue
        table, fit, error = recover(name, captures['plain'], protected, head, report['fits'][name])
        arms[name] = store_table(directory, name, table, error)
        print(name, 'reproduced', flush=True)
        if name.startswith('edit_TC'):
            null = c.analysis.placebo(fit, 0)
            c.require(np.allclose(np.linalg.norm(null, axis=0), fit['row_norms'], rtol=1e-12, atol=1e-14)
                      and np.max(abs(table['H'] @ null)) <= 1e-6, 'Invalid placebo')
            placebo = dict(table, delta=null, labels=np.full_like(table['labels'], -1))
            group = name.replace('edit_TC', 'placebo')
            arms[group] = store_table(directory, group, placebo, error)
    c.require(set(arms) == set(c.COUNTS), 'Incomplete coefficient reproduction')
    c.protected_cases()
    recheck()
    c.verify_primary()
    receipt = dict(primary_sha256=c.PRIMARY_SHA, primary_analysis_sha256=c.ANALYSIS_SHA,
                   protected_v154_sha256=c.PROTECTED_SHA, new_generations=0, new_models=0,
                   report_statistics_identical=True, arms=arms,
                   code_sha256=c.code_receipt(['research/e1/common.py', 'research/e1/recover.py']))
    c.write_new(directory / 'receipt.json', receipt)
    print(c.sha(directory / 'receipt.json'), flush=True)


if __name__ == '__main__':
    main()
