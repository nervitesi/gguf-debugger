"""Verify E1-v2 stage receipts, exclusions and held-out outcomes without loading a model."""
import argparse
from collections import Counter
import json
import math

from . import candidates, contrast, verify
from .verify import HERE, REPO, check, digest, equal, read


PLAN_SHA = 'a5a799b24e0a8c70fe51546f3093738266341dacaf738a6fbcf7fb3516a6ff88'


def inspect(name, fit, variants, doc):
    placebo = name.startswith('placebo')
    half = name[-1]
    expected = [k for k, item in variants.items() if item['half'] == half and item['rule'] != 'ceil'
                and (not name.startswith('edit_T_') or item['role'] == 'target')]
    equal(fit['training_ids'], expected, 'Original source cohort')
    labels = Counter(y for k in expected for y in variants[k]['desired_token_ids_including_EOS'])
    states = sum(labels.values()) + 277
    check(doc['arm'] == name and doc['plan_sha256'] == PLAN_SHA and fit['states'] == states
          and doc['source_sha256'] == fit['table_sha256'], 'Rounding source')
    selected = doc['rows']
    equal([r['row_id'] for r in selected], fit['active_ids'], 'Missing or repeated row')
    failures = []
    timeouts = 0
    for r in selected:
        n = 0 if placebo else labels[r['row_id']]
        check(r['targets'] == n and r['protected'] == states-n and type(r['feasible']) is bool
              and math.isfinite(r['seconds']) and r['seconds'] >= 0 and r['norm_box_upper_bound'] <= 10,
              'Constraint counts')
        if not r['feasible']:
            failures.append(r['row_id'])
            timeouts += int(r['status'] == 1 and 'time limit' in r['message'].lower())
            continue
        check(r['status'] in (0, 1) and r['winners_preserved'] is True and 0 <= r['drift'] <= .00099
              and 0 <= r['stored_norm'] <= 10 and (r['minimum_margin'] is None if placebo
                                                  else r['minimum_margin'] >= 1.), 'Stored row gates')
        for k in ('stored_sha256', 'bit_sha256'):
            check(len(bytes.fromhex(r[k])) == 32, 'Row digest')
    joint = doc['joint']
    if failures:
        check(joint is None and not doc['eligible'] and 'stored_sha256' not in doc, 'Incomplete matrix')
    else:
        count = states if placebo else 277
        check(joint['targets'] == states - count and joint['protected'] == count, 'Joint mask')
        passed = joint['maximum_cross_drift'] <= .00099 and joint['maximum_norm'] <= 10
        passed = passed and not joint['incorrect_winners']
        for field in ('minimum_margin', 'minimum_predicted_margin'):
            if placebo:
                check(joint[field] is None, 'Placebo margin')
            else:
                passed = passed and joint[field] >= 1.
        check(doc['eligible'] is joint['passed'] is passed, 'Joint result')
        check(('stored_sha256' in doc) is passed, 'Stored matrix receipt')
    check(type(doc['eligible']) is bool, 'Eligibility')
    return dict(arm=name, rows=len(selected), feasible=len(selected)-len(failures), failed_ids=failures,
                solver_status_counts=dict(Counter(str(row['status']) for row in selected)),
                no_valid_solution_at_time_limit=timeouts, seconds=sum(row['seconds'] for row in selected),
                eligible=doc['eligible'], stored_joint_matrix_checked=doc['eligible'])


def rounding(variants, solutions):
    plan = read(HERE / 'rounding-plan.json', PLAN_SHA)
    check(plan['solutions_sha256'] == digest(HERE / 'solutions.json'), 'Solution hashes')
    for file, value in plan['code_sha256'].items():
        check(digest(REPO / file) == value, file)
    reports = []
    for name in plan['order']:
        path = HERE / 'rounding' / (name + '.json')
        stats = inspect(name, solutions['arms'][name], variants, read(path))
        reports.append(dict(**stats, report_sha256=digest(path)))
    count = sum(x['rows'] for x in reports)
    check(count == plan['rows'] == 145, 'Rounding coverage')
    audit = dict(plan_sha256=PLAN_SHA, rows=count, feasible=sum(x['feasible'] for x in reports),
                 seconds=sum(x['seconds'] for x in reports), arms=reports, independent_stored_checks='eligible only',
                 eligible=[x['arm'] for x in reports if x['eligible']])
    equal(audit, read(HERE / 'rounding/audit.json'), 'Rounding audit')
    return audit


def inventory(audit, accepted, groups):
    check(set(accepted) == set(audit['eligible']), 'Missing or ineligible export')
    equal(sorted(groups), sorted(['base', 'in_context', *[k for k, ok in accepted.items() if ok]]),
          'Free cohorts')
    eligible = [k for k, ok in accepted.items() if ok]
    check(80 + 40*len(eligible) <= 320, 'Registered budget')
    return dict(matrices=len(audit['arms']), rows=audit['rows'], feasible=audit['feasible'],
                timeouts_without_solution=sum(x['no_valid_solution_at_time_limit'] for x in audit['arms']),
                excluded_before_export=[x['arm'] for x in audit['arms'] if not x['eligible']],
                exported=audit['eligible'], admitted=eligible, registered_free=80 + 40*len(eligible),
                missing_by_design=320-80-40*len(eligible), additional_exploratory=80)


def compute():
    _, variants, docs, free, index = verify.inputs()
    basic = verify.compute()
    equal(basic, read(HERE / 'summary.json'), 'Primary, reference and generated outcomes')
    gap = read(HERE / 'contrast.json')
    gap.pop('row_effects')
    equal(contrast.portable(), gap, 'Tie operators')
    audit = rounding(variants, docs['solutions'])
    accepted = {p.stem: read(p)['passed'] for p in sorted((HERE / 'native').glob('*.json'))}
    groups = sorted(p.stem for p in (HERE / 'free').glob('*.json'))
    stats = inventory(audit, accepted, groups)
    valid = stats['admitted']
    check(set(valid) == {p.stem for p in (HERE / 'predictions').glob('*.json')}, 'Prediction coverage')
    native = Counter()
    models = {}
    for family in ('edit_TC', 'edit_T', 'placebo'):
        names = [name for name in valid if name.split('_on_')[0] == family]
        if len(names) == 2:
            study = candidates.compute(family)
            equal(study, read(HERE / 'candidates' / (family + '.json')), 'Pooled ' + family)
            for name in names:
                models[name] = study['folds'][name]
        elif names:
            name, = names
            record, _ = candidates.fold(name, variants, docs, free, index)
            models[name] = record
    for info in models.values():
        native.update({k: info['validation'][k] for k in ('calls', 'cpu', 'metal')})
    check(all(accepted.values()), 'Inspect failed native contexts separately before summarizing')
    check(native['calls'] == native['cpu'] + native['metal'], 'Native coverage')
    return dict(verdict=basic['primary']['verdict'], **stats, cpu_forced_captures=160,
                native_validation=dict(native), models=models, audit_sha256=digest(HERE / 'rounding/audit.json'),
                subject_to_lab_verification=['trace payloads', 'model bytes', 'individual solver witnesses'])


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--json', action='store_true')
    options = args.parse_args()
    result = compute()
    if options.json:
        print(json.dumps(result, indent=1, allow_nan=False))
    else:
        equal(result, read(HERE / 'closure.json'), 'Closure receipt')
        print('E1 verified', result['verdict'], 'eligible', result['admitted'])
        print('Forced', result['cpu_forced_captures'], 'validation', result['native_validation'],
              'free', result['registered_free'], 'exploratory', result['additional_exploratory'])
