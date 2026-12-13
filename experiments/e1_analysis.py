"""E1 primary analysis: readout edit fitted on one half of the name-sets,
evaluated exactly on the held-out half by teacher forcing.

Arms (pre-registered): base, edit_TC (targets and controls of the training
half), edit_T (targets only, the current practice), placebo (random directions
in the null space of the edit_TC constraints, per-row norm matched, 5 seeds),
in_context (base head on one-shot prompts).

Primary endpoint: pair consistency on held-out minimal pairs, i.e. the reference
path is the greedy path for BOTH members. Compare edit_TC to base and placebo,
group paraphrases, and count losses on all at-risk controls. The head is read
with a minimal GGUF parser, nothing imported from gguf_debugger.
"""
import json
import math
import struct
from collections import Counter
from pathlib import Path

import numpy as np

EOS = 151645
MARGIN = 1.1
RCOND = 1e-6
RESIDUAL = 1e-6
ROW_NORM_CAP = 10.0
PLACEBO_SEEDS = (0, 1, 2, 3, 4)
ALPHA = 0.05
MAX_BREAK_RATE = 0.10
TOPK = 160


# ------------------------------------------------------------------ head
def gguf_output_weight(path):
    with open(path, 'rb') as f:
        data = f.read(64 << 20)
    pos = 4
    def take(fmt):
        nonlocal pos
        v = struct.unpack_from('<' + fmt, data, pos)
        pos += struct.calcsize('<' + fmt)
        return v[0]
    def string():
        nonlocal pos
        n = take('Q'); s = data[pos:pos + n].decode('utf-8', 'replace'); pos += n
        return s
    scalar = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def value(t):
        if t in scalar:
            return take(scalar[t])
        if t == 8:
            return string()
        et, n = take('I'), take('Q')
        return [value(et) for _ in range(n)]
    assert data[:4] == b'GGUF'
    _, n_t, n_kv = take('I'), take('Q'), take('Q')
    kv = {}
    for _ in range(n_kv):
        k = string(); kv[k] = value(take('I'))
    tensors = {}
    for _ in range(n_t):
        name = string(); nd = take('I'); dims = [take('Q') for _ in range(nd)]
        tensors[name] = (dims, take('I'), take('Q'))
    align = kv.get('general.alignment', 32)
    start = (pos + align - 1) // align * align
    dims, typ, off = tensors['output.weight']
    assert typ == 1, 'F16 output head expected'
    width, vocab = dims
    return np.memmap(path, dtype='<f2', mode='r', offset=start + off, shape=(vocab, width))


class Head:
    """Base head W (vocab x width). Accepts a GGUF path or an explicit array (tests)."""
    def __init__(self, source):
        self.W = gguf_output_weight(source) if isinstance(source, (str, Path)) else np.asarray(source)
        self.vocab, self.width = self.W.shape

    def rows(self, ids):
        return np.asarray(self.W[np.asarray(ids)], dtype=np.float64)

    def scan(self, H, keep_rows=(), block=16384):
        """Exact per-state top-K of base logits plus the logits of keep_rows."""
        H = np.asarray(H, dtype=np.float64)
        top_v = np.full((len(H), 0), -np.inf); top_i = np.zeros((len(H), 0), dtype=np.int64)
        for s in range(0, self.vocab, block):
            L = H @ np.asarray(self.W[s:s + block], dtype=np.float64).T
            idx = np.arange(s, s + L.shape[1])
            v = np.concatenate([top_v, L], axis=1); i = np.concatenate([top_i, np.broadcast_to(idx, L.shape)], axis=1)
            k = min(TOPK, v.shape[1])
            part = np.argpartition(-v, k - 1, axis=1)[:, :k]
            top_v = np.take_along_axis(v, part, 1); top_i = np.take_along_axis(i, part, 1)
        order = np.argsort(-top_v, axis=1, kind='stable')
        keep = np.asarray(sorted(set(keep_rows)), dtype=np.int64)
        return {'top_v': np.take_along_axis(top_v, order, 1), 'top_i': np.take_along_axis(top_i, order, 1),
                'keep_ids': keep, 'keep_v': H @ self.rows(keep).T if len(keep) else np.zeros((len(H), 0))}


# ------------------------------------------------------------------ fit
def compile_targets(scan, labels, row_ids, margin=MARGIN):
    col = {t: j for j, t in enumerate(row_ids)}
    kpos = {int(t): j for j, t in enumerate(scan['keep_ids'])}
    sel = scan['keep_v'][:, [kpos[t] for t in row_ids]]
    unsel = np.array([next(v for v, i in zip(scan['top_v'][r], scan['top_i'][r]) if int(i) not in col)
                      for r in range(len(labels))])
    B = np.zeros((len(labels), len(row_ids)))
    for r, t in enumerate(labels):
        if t == -1:
            continue
        j = col[t]
        other = max(unsel[r], max((sel[r, k] for k in range(len(row_ids)) if k != j), default=-np.inf))
        B[r, j] = max(0.0, margin - (sel[r, j] - other))
    return B, sel, unsel


def solve(H, B):
    H = np.asarray(H, dtype=np.float64)
    dW, _, rank, sv = np.linalg.lstsq(H, B, rcond=RCOND)
    return dW, int(rank), float(np.max(np.abs(H @ dW - B))) if B.size else 0.0


def fit_arm(head, H, labels, protected_H, margin=MARGIN):
    """One joint minimum-norm readout solve with the V150 gates. Returns dict; dW None if rejected."""
    Hc = np.vstack([np.asarray(protected_H, dtype=np.float64), np.asarray(H, dtype=np.float64)])
    lab = np.concatenate([np.full(len(protected_H), -1), np.asarray(labels)])
    row_ids = sorted({int(t) for t in lab if t != -1})
    scan = head.scan(Hc, keep_rows=row_ids)
    B, sel, unsel = compile_targets(scan, lab, row_ids, margin)
    dW, rank, resid = solve(Hc, B)
    norms = np.linalg.norm(dW, axis=0)
    new = sel + Hc @ dW
    margins = []
    for r, t in enumerate(lab):
        if t == -1:
            continue
        j = row_ids.index(int(t))
        other = max(unsel[r], max((new[r, k] for k in range(len(row_ids)) if k != j), default=-np.inf))
        margins.append(new[r, j] - other)
    gates = {'residual': resid <= RESIDUAL, 'row_norms': bool(np.all(norms <= ROW_NORM_CAP)),
             'joint_margins': bool(min(margins) >= margin - 1e-6) if margins else False}
    ok = all(gates.values())
    active = [j for j in range(len(row_ids)) if np.any(B[:, j] != 0)]
    return {'accepted': ok, 'gates': gates, 'rank': rank, 'residual': resid, 'constraints': len(Hc),
            'row_ids': row_ids, 'active_rows': [row_ids[j] for j in active], 'row_norms': norms.tolist(),
            'min_training_margin': float(min(margins)) if margins else None,
            'dW': dW if ok else None, 'Hc': Hc}


def placebo(fit, seed):
    """Random per-row directions in the null space of the fit's constraints, norm matched to the edit."""
    U, S, Vt = np.linalg.svd(fit['Hc'], full_matrices=True)
    rank = int((S > RCOND * S[0]).sum())
    N = Vt[rank:]
    if len(N) == 0:
        return None
    rng = np.random.default_rng(seed)
    dW = np.zeros_like(fit['dW'])
    for j, norm in enumerate(fit['row_norms']):
        if norm == 0:
            continue
        u = N.T @ (N @ rng.standard_normal(fit['Hc'].shape[1]))
        dW[:, j] = u * (norm / np.linalg.norm(u))
    return dW


# ------------------------------------------------------------------ evaluation
def evaluate_path(scan, H, labels, row_ids=(), dW=None):
    """Greedy correctness of every teacher-forced state under base head + dW on row_ids."""
    # Unselected tokens keep their base logits, so the top-K base entries outside
    # row_ids contain the best unselected competitors (K >= |row_ids| + 2).
    H = np.asarray(H, dtype=np.float64)
    rows = list(row_ids)
    rowset = set(rows)
    assert TOPK >= len(rows) + 2
    kpos = {int(t): j for j, t in enumerate(scan['keep_ids'])}
    out = []
    for r, t in enumerate(labels):
        cand = [(float(v), int(i)) for v, i in zip(scan['top_v'][r], scan['top_i'][r]) if int(i) not in rowset]
        if rows:
            new = scan['keep_v'][r, [kpos[x] for x in rows]] + (H[r] @ dW if dW is not None else 0.0)
            cand += [(float(v), x) for v, x in zip(new, rows)]
        cand.sort(key=lambda c: (-c[0], c[1]))
        winner = cand[0]
        desired = next((c for c in cand if c[1] == t), None)
        runner = next(c for c in cand if c[1] != t)
        out.append({'correct': winner[1] == t, 'winner': winner[1],
                    'margin': None if desired is None else desired[0] - runner[0]})
    return out


def mcnemar_one_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n


def run_analysis(head, variants, captures, protected_H, in_context_captures=None):
    """captures[vid] = (H frames x width, labels incl. EOS). Returns the full report and the verdict."""
    by_id = {v['id']: v for v in variants}
    report = {'fits': {}, 'variants': {}, 'pairs': [], 'arms': ['base', 'edit_TC', 'edit_T', 'placebo', 'in_context']}
    edits = {}
    for half in ('A', 'B'):
        train = [v for v in variants if v['half'] == half and v['rule'] != 'ceil']
        for arm, members in (('edit_TC', train), ('edit_T', [v for v in train if v['role'] == 'target'])):
            H = np.vstack([captures[v['id']][0] for v in members])
            lab = np.concatenate([captures[v['id']][1] for v in members])
            fit = fit_arm(head, H, lab, protected_H)
            edits[(half, arm)] = fit
            report['fits'][f'{arm}_on_{half}'] = {k: v for k, v in fit.items() if k not in ('dW', 'Hc')}
        fit = edits[(half, 'edit_TC')]
        edits[(half, 'placebo')] = [placebo(fit, s) for s in PLACEBO_SEEDS] if fit['accepted'] else None
    for v in variants:
        held_by = 'B' if v['half'] == 'A' else 'A'  # an edit fitted on the other half evaluates this variant
        H, lab = captures[v['id']]
        rows_all = set()
        for arm in ('edit_TC', 'edit_T'):
            rows_all |= set(edits[(held_by, arm)]['row_ids'])
        scan = head.scan(H, keep_rows=rows_all | set(int(x) for x in lab))
        res = {'base': evaluate_path(scan, H, lab)}
        for arm in ('edit_TC', 'edit_T'):
            fit = edits[(held_by, arm)]
            res[arm] = evaluate_path(scan, H, lab, fit['row_ids'], fit['dW']) if fit['accepted'] else None
        pl = edits[(held_by, 'placebo')]
        fit = edits[(held_by, 'edit_TC')]
        res['placebo'] = [evaluate_path(scan, H, lab, fit['row_ids'], d) if d is not None else None for d in pl] if pl else None
        if in_context_captures is not None and v['id'] in in_context_captures:
            Hi, li = in_context_captures[v['id']]
            res['in_context'] = evaluate_path(head.scan(Hi, keep_rows=set(int(x) for x in li)), Hi, li)
        summary = {}
        for arm, r in res.items():
            if arm == 'placebo':
                summary[arm] = None if r is None else [None if x is None else all(f['correct'] for f in x) for x in r]
            else:
                summary[arm] = None if r is None else all(f['correct'] for f in r)
        fork = v.get('pair_fork_index')
        report['variants'][v['id']] = {'rule': v['rule'], 'role': v['role'], 'family': v['family'], 'half': v['half'],
                                       'evaluated_by_fit_on': held_by, 'reference_path_greedy': summary,
                                       'fork_correct': {a: (None if r is None or fork is None or a == 'placebo' else r[fork]['correct']) for a, r in res.items()},
                                       'first_wrong_frame': {a: (None if r is None or a == 'placebo' else next((i for i, f in enumerate(r) if not f['correct']), None)) for a, r in res.items()}}
    seen = set()
    for v in variants:
        if not v['pair_id'] or v['id'] in seen or v['role'] != 'target':
            continue
        w = by_id[v['pair_id']]
        seen |= {v['id'], w['id']}
        T, C = report['variants'][v['id']]['reference_path_greedy'], report['variants'][w['id']]['reference_path_greedy']
        pair = {'target': v['id'], 'control': w['id'], 'family': v['family'],
                'name_set': v['name_set'], 'base_control': C['base']}
        for arm in ('base', 'edit_TC', 'edit_T', 'in_context'):
            pair[arm] = None if T.get(arm) is None or C.get(arm) is None else bool(T[arm] and C[arm])
        pt, pc = T.get('placebo'), C.get('placebo')
        pair['placebo_per_seed'] = None if not pt or not pc else [None if a is None or b is None else bool(a and b) for a, b in zip(pt, pc)]
        seeds = pair['placebo_per_seed']
        pair['placebo_any_seed'] = any(seeds) if seeds and None not in seeds else None
        pair['edit_TC_fixed_target'] = bool(T['edit_TC']) and not T['base'] if T.get('edit_TC') is not None else None
        pair['edit_TC_broke_control'] = bool(C['base']) and not C['edit_TC'] if C.get('edit_TC') is not None else None
        pair['edit_T_fixed_target'] = bool(T['edit_T']) and not T['base'] if T.get('edit_T') is not None else None
        pair['edit_T_broke_control'] = bool(C['base']) and not C['edit_T'] if C.get('edit_T') is not None else None
        report['pairs'].append(pair)
    ceil = [r['reference_path_greedy'] for r in report['variants'].values()
            if r['rule'] == 'ceil' and r['reference_path_greedy']['base']]
    report['ceil_controls'] = {
        arm: {'eligible': len(ceil), 'broken': sum(c.get(arm) is False for c in ceil),
              'unobserved': sum(c.get(arm) is None for c in ceil)}
        for arm in ('edit_TC', 'edit_T')}
    report['ceil_controls_broken'] = {a: c['broken'] for a, c in report['ceil_controls'].items()}
    # Bind the design to the input variants before examining pair outcomes.
    # The native path verifies all 80 registered variants. Synthetic studies
    # can instead exercise the same calculation with a single family.
    families = {v['family'] for v in variants if v['role'] == 'target'}
    report['verdict'] = decide(report, families=families)
    return report


def paired_test(pairs, reference, *, group_names=False):
    """Exact signs of changes, optionally summing the two phrasings before counting."""
    differences = {}
    for i, pair in enumerate(pairs):
        key = (pair['family'], pair['name_set']) if group_names else i
        change = int(pair['edit_TC']) - int(pair[reference])
        differences[key] = differences.get(key, 0) + change
    b = sum(x > 0 for x in differences.values())
    c = sum(x < 0 for x in differences.values())
    return {'b': b, 'c': c, 'ties': len(differences) - b - c,
            'p_value_one_sided': mcnemar_one_sided(b, c)}


def control_losses(pairs, arm):
    """All previously correct controls are at risk, even away from a fixed target."""
    at_risk = [p for p in pairs if p['base_control']]
    flags = [p.get(arm + '_broke_control') for p in at_risk]
    if any(type(x) is not bool for x in flags):
        return len(at_risk), None, None
    return len(at_risk), sum(flags), sum(flags) / len(flags) if flags else None


def decide(report, *, families=('D', 'T')):
    inconclusive = {'verdict': 'inconclusive', 'meaning': 'Incomplete paired or control evidence.'}
    if not isinstance(report, dict) or not isinstance(report.get('fits'), dict):
        return inconclusive
    fits = [report['fits'].get(f'edit_TC_on_{h}') for h in ('A', 'B')]
    if any(not isinstance(fit, dict) or type(fit.get('accepted')) is not bool for fit in fits):
        return inconclusive
    if not all(fit['accepted'] for fit in fits):
        return {'verdict': 'infeasible_contrast_fit',
                'meaning': 'At least one fit failed a gate on these constraints.'}
    # Check the scheduled design, not just groups that survived into a report.
    expected = {(family, i): 2 for family in families for i in range(8)}
    pairs = report.get('pairs')
    if not expected or not isinstance(pairs, list) or len(pairs) != sum(expected.values()):
        return inconclusive
    for p in pairs:
        if not isinstance(p, dict):
            return inconclusive
        seeds = p.get('placebo_per_seed')
        if (any(type(p.get(k)) is not bool for k in ('base', 'base_control', 'edit_TC',
                'edit_TC_fixed_target', 'edit_TC_broke_control', 'placebo_any_seed'))
                or not isinstance(seeds, list) or len(seeds) != len(PLACEBO_SEEDS)
                or any(type(x) is not bool for x in seeds) or any(seeds) != p['placebo_any_seed']
                or type(p.get('name_set')) is not int or type(p.get('family')) is not str
                or any(not isinstance(p.get(k), str) or not p[k] for k in ('target', 'control'))
                or (p['base'] and (not p['base_control'] or p['edit_TC_fixed_target']))
                or (p['edit_TC_broke_control'] and (not p['base_control'] or p['edit_TC']))):
            return inconclusive
        # A previously correct control and a previously incorrect pair imply
        # the target was wrong. Its repair succeeds iff the control survives.
        if p['base_control'] and not p['base']:
            if p['edit_TC'] != (p['edit_TC_fixed_target'] and not p['edit_TC_broke_control']):
                return inconclusive
    groups = Counter((p['family'], p['name_set']) for p in pairs)
    if (groups != expected or len({p[k] for p in pairs for k in ('target', 'control')}) != 2 * len(pairs)
            or not isinstance(report.get('ceil_controls'), dict)):
        return inconclusive
    ceil = report['ceil_controls'].get('edit_TC')
    if (not isinstance(ceil, dict)
            or any(type(ceil.get(k)) is not int for k in ('broken', 'eligible', 'unobserved'))
            or ceil['unobserved'] != 0 or not 0 <= ceil['broken'] <= ceil['eligible'] <= 16):
        return inconclusive
    against_placebo = paired_test(pairs, 'placebo_any_seed')
    against_base = paired_test(pairs, 'base')
    grouped = {k: paired_test(pairs, k, group_names=True) for k in ('base', 'placebo_any_seed')}
    fixed = [p for p in pairs if p['edit_TC_fixed_target']]
    n, losses, rate = control_losses(pairs, 'edit_TC')
    n_t, losses_t, rate_t = control_losses(pairs, 'edit_T')
    out = {'pairs_evaluated': len(pairs),
           'edit_TC_consistent': sum(p['edit_TC'] for p in pairs),
           'placebo_consistent': sum(p['placebo_any_seed'] for p in pairs),
           'base_consistent': sum(p['base'] for p in pairs),
           'mcnemar_b': against_placebo['b'], 'mcnemar_c': against_placebo['c'],
           'p_value_one_sided': against_placebo['p_value_one_sided'],
           'vs_base': against_base, 'vs_placebo': against_placebo, 'by_name_set': grouped,
           'vs_in_context': (paired_test(pairs, 'in_context')
                             if all(type(p.get('in_context')) is bool for p in pairs) else None),
           'edit_TC_targets_fixed': len(fixed),
           'edit_TC_controls_broken_among_fixed': sum(p['edit_TC_broke_control'] for p in fixed),
           'edit_TC_controls_eligible': n, 'edit_TC_controls_broken': losses, 'break_rate': rate,
           'edit_T_controls_eligible': n_t, 'edit_T_controls_broken': losses_t, 'edit_T_break_rate': rate_t,
           'ceil_controls': ceil,
           'secondary_per_seed_mcnemar': [
               {'seed': seed, **paired_test([{**p, 'seed': p['placebo_per_seed'][i]} for p in pairs], 'seed')}
               for i, seed in enumerate(PLACEBO_SEEDS)],
           'family_consistency': {
               fam: {arm: sum(p['family'] == fam and bool(p.get(arm)) for p in pairs)
                     for arm in ('base', 'edit_TC', 'edit_T', 'in_context', 'placebo_any_seed')}
               for fam in sorted({p['family'] for p in pairs})}}
    if ceil['broken'] or (rate is not None and rate > MAX_BREAK_RATE):
        out.update(verdict='control_regression',
                   meaning='The edit exceeds the paired control loss limit or breaks a held-out ceil control.')
    elif rate is None:
        out.update(verdict='inconclusive', meaning='No paired baseline-correct controls to test preservation.')
    elif all(t['p_value_one_sided'] < ALPHA for t in (against_placebo, against_base, *grouped.values())):
        out.update(verdict='rule_evidence',
                   meaning='Reference paths improve over base and placebo within the registered control limits. '
                           'Exploratory evidence on correlated families, before rounding or free generation.')
    else:
        out.update(verdict='inconclusive',
                   meaning='The paired and grouped comparisons do not jointly establish transfer.')
    return out


def save_report(report, path):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    text = json.dumps(clean(report), indent=1, allow_nan=False)
    with Path(path).open('x') as out:
        out.write(text + '\n')
