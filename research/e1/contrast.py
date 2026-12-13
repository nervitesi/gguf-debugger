"""Descriptive analysis of the tie operator on recorded E1 paths. No new fits or prompts."""
import argparse
import json
import math
from statistics import median

from . import verify as v


OPS = (2651, 366)  # space followed by <= or <
PAIR = ('T4P1-tie_first', 'T4P1-tie_second')


def gap_stats(entries):
    """Both signs must be right. A positive difference alone is insufficient."""
    return dict(pairs=len(entries), correct_order=sum(a > b for a, b in entries),
                opposite_and_correct=sum(a > 0 > b for a, b in entries),
                always_le=sum(min(a, b) > 0 for a, b in entries),
                always_lt=sum(max(a, b) < 0 for a, b in entries),
                median_separation=median(a-b for a, b in entries),
                mean_center=math.fsum((a+b)/2 for a, b in entries)/len(entries))


def portable():
    _, variants, docs, _, tokens = v.inputs()
    vocab = tokens['observed_pieces_hex']
    v.check([bytes.fromhex(vocab[str(k)]) for k in OPS] == [b' <=', b' <'], 'Operator ids')
    paths = docs['paths']['variants']
    groups = {}
    for key, item in variants.items():
        if item['rule'] != 'tie_first':
            continue
        mate = item['pair_id']
        i = paths[key]['fork']
        y, z = [variants[k]['desired_token_ids_including_EOS'] for k in (key, mate)]
        v.check(y[:i] == z[:i] and (y[i], z[i]) == OPS and variants[mate]['rule'] == 'tie_second',
                'Different prefix or operator')
        for arm, left in paths[key]['arms'].items():
            right = paths[mate]['arms'][arm]
            pair = left['fork_own_minus_partner'], -right['fork_own_minus_partner']
            groups.setdefault(arm, []).append(pair)
    v.check(all(len(pairs) == 16 for pairs in groups.values()), 'Coverage')
    a = v.read(v.HERE / 'free/edit_T_on_A.json')
    base = {r['id']: r for r in docs['free/base']['rows']}
    edited = {r['id']: r for r in a['rows']}
    native = {}
    for k in PAIR:
        row = edited[k]
        split = row['comparison']['split']
        j = paths[k]['fork']
        ref = variants[k]['desired_token_ids_including_EOS']
        v.check(split['step_1based'] == j + 1 and base[k]['token_ids'][:j] == row['token_ids'][:j] == ref[:j]
                and split['reference_id'] == base[k]['token_ids'][j] == OPS[1]
                and split['actual_id'] == row['token_ids'][j] == OPS[0], 'Reached native split')
        old, new = [-x for x in split['score_previous_minus_new']]
        native[k] = dict(step_1based=j+1, base_le_minus_lt=old, edited_le_minus_lt=new,
                         shift=new-old, base_pass=base[k]['assessment']['all_pass_and_eog'],
                         edited_pass=row['assessment']['all_pass_and_eog'])
    return dict(forced_fork={k: gap_stats(x) for k, x in groups.items()}, native=native)


def from_lab(report):
    """Separate the two rows in the observed shift. Retain only signed effects."""
    import numpy as np
    from . import common as c, free, predictions as p

    name = 'edit_T_on_A'
    model, _, _ = free.model_for(name)
    old = p.rows(c.BASE, list(OPS))
    delta = p.rows(model, list(OPS)) - old
    output = {}
    bindings = c.read(c.HERE / 'captures.json')['output_sha256']
    for k, r in report['native'].items():
        i = r['step_1based'] - 1
        src = c.PRIMARY / (k + '-plain.jsonl')
        for ext in ('', '.data.bin', '.logits.bin'):
            v.check(c.sha(str(src)+ext) == bindings[src.name+ext], 'Forced data')
        _, _, original, hidden = c.read_trace(src)
        h = hidden[i].astype(float)
        for group, label, matrix in [('base', 'base_le_minus_lt', old), (name, 'edited_le_minus_lt', old+delta)]:
            file = free.FREE / group / (k + '.jsonl')
            hashes = c.read(c.HERE / 'free' / (group+'.json'))['output_sha256']
            for ext in ('', '.logits.bin'):
                v.check(c.sha(str(file)+ext) == hashes[file.name+ext], 'Generated data')
            actual = c.read_trace(file, tensors=False)[2]
            if group == 'base':
                v.check(original[:i+1].tobytes() == actual[:i+1].tobytes(), 'Wrong input')
            scores = actual[i, list(OPS)].astype(float)
            v.check(abs(matrix @ h - scores).max() < 1e-5 and scores[0]-scores[1] == r[label], 'Gap mismatch')
        terms = h * (delta[0] - delta[1])
        shifts = delta @ h
        total = math.fsum(terms)
        v.check(abs(total-r['shift']) < 1e-5, 'Shift mismatch')
        output[k] = dict(le_shift=float(shifts[0]), lt_shift=float(shifts[1]), predicted_shift=total,
                         top_dimensions=[dict(index=int(j), effect=float(terms[j]))
                                         for j in np.argsort(-abs(terms))[:5]])
    return output


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--lab', action='store_true', help='Recompute effects from native files.')
    report = portable()
    if args.parse_args().lab:
        report['row_effects'] = from_lab(report)
        print(json.dumps(report, indent=1, allow_nan=False))
    else:
        saved = v.read(v.HERE / 'contrast.json')
        effects = saved.pop('row_effects')
        v.equal(saved, report, 'Operator summary')
        for key in PAIR:
            e = effects[key]
            v.check(abs(e['le_shift']-e['lt_shift']-e['predicted_shift']) < 1e-9 and
                    abs(e['predicted_shift']-report['native'][key]['shift']) < 1e-5, 'Signed shifts')
        for arm, r in report['forced_fork'].items():
            print(arm, r['correct_order'], 'ordered,', r['opposite_and_correct'], 'correct signs')
