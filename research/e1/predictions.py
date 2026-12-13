"""Read the actual exported rows and predict held-out choices using only V134 activations."""
import argparse
from collections import Counter

import numpy as np

from gguf_debugger.reader import GGUF

from . import common as c, decisions, free


def rows(model, edited):
    with GGUF(model) as f:
        head = f.tensor('output.weight')
        c.require(head['type'] == 'F16' and head['dimensions'] == [c.WIDTH, c.VOCAB], 'Readout layout')
        reader = np.memmap(model, mode='r', offset=head['file_offset'], dtype='<f2',
                           shape=(c.VOCAB, c.WIDTH))
        return reader[edited].astype(float)


def predict(before, hidden, stored, edited, desired, actual, generated, ideal):
    """Only compare free logits through the first different token, inclusive."""
    ids = np.asarray(edited)
    computed = hidden.astype(float) @ stored.T
    z = before.astype(float)
    z[:, ids] = computed
    steps = np.arange(len(desired))
    best = z.argmax(axis=1)
    target = z[steps, desired].copy()
    z[steps, desired] = -np.inf
    runner = z.argmax(axis=1)
    margins = target - z[steps, runner]
    divergence = next((i for i, (a, b) in enumerate(zip(desired, generated)) if a != b), None)
    matched = divergence + 1 if divergence is not None else min(len(desired), len(generated))
    actual_ids = actual.argmax(axis=1)
    c.require(actual_ids.tolist() == generated, 'Mismatch with raw argmax')
    c.require(matched > 0 and not free.common_logits(before, actual, matched, ids.tolist()),
              'Changed unedited logit')
    error = float(abs(computed[:matched] - actual[:matched, ids]).max())
    exact_errors = np.flatnonzero(best[:matched] != actual_ids[:matched]).tolist()
    ideal_errors = np.flatnonzero(np.asarray(ideal[:matched]) != actual_ids[:matched]).tolist()
    changed = np.flatnonzero(np.asarray(ideal) != best).tolist()
    actual_margin = None
    if divergence is not None:
        i = divergence
        actual_margin = float(actual[i, desired[i]]) - float(actual[i, generated[i]])
    return dict(shared_inputs=matched, first_free_error=divergence, stored_winners=best.tolist(),
                stored_desired_margin=margins.tolist(), actual_margin_at_error=actual_margin,
                max_edited_error=error, f64_vs_stored_disagreements=changed,
                f64_vs_native_disagreements=ideal_errors, stored_vs_native_disagreements=exact_errors)


def analyze(name):
    model, model_sha, edited = free.model_for(name)
    receipt = c.HERE / 'free' / (name + '.json')
    c.require(c.sha(receipt) == c.sha(free.FREE / name / 'report.json'), 'Unpublished results')
    report = c.read(receipt)
    c.require(report['arm'] == name and report['edited_ids'] == edited and report['model_sha256'] == model_sha,
              'Model mismatch')
    stored = rows(model, edited)
    known = c.read(c.HERE / 'decisions.json')['observed_pieces_hex']
    observed = {c.END}
    details = {}
    counts = Counter()
    variants = {v['id']: v for v in free.cohort(name)}
    c.exact(list(variants), [r['id'] for r in report['rows']], 'Held-out order')
    bindings = c.read(c.HERE / 'captures.json')['output_sha256']
    ideal = c.read(c.HERE / 'paths.json')['variants']
    arm = 'placebo_0' if name.startswith('placebo') else name.split('_on_')[0]
    for row in report['rows']:
        key = row['id']
        source = c.PRIMARY / (key + '-plain.jsonl')
        path = free.FREE / name / (key + '.jsonl')
        for file in free.expected_paths(variants[key]):
            c.require(c.sha(path.parent / file) == report['output_sha256'][file], 'Output digest')
        for suffix in ('', '.data.bin', '.logits.bin'):
            c.require(c.sha(str(source) + suffix) == bindings[source.name + suffix], 'Original digest')
        _, _, before, h = c.read_trace(source)
        _, _, actual, _ = c.read_trace(path, tensors=False)
        y = variants[key]['desired_token_ids_including_EOS']
        ids = row['token_ids']
        record = predict(before, h, stored, edited, y, actual, ids, ideal[key]['arms'][arm]['winners'])
        observed.update(ids)
        observed.update(record['stored_winners'])
        details[key] = record
        counts.update(reference_states=len(y), common_to_real_generation=record['shared_inputs'],
                      stored_native_top1_differences=len(record['stored_vs_native_disagreements']),
                      ideal_native_top1_differences=len(record['f64_vs_native_disagreements']),
                      rounding_top1_differences=len(record['f64_vs_stored_disagreements']),
                      stored_predicts_exact=int(record['stored_winners'] == y),
                      ideal_predicts_exact=int(ideal[key]['arms'][arm]['first_error'] is None),
                      observed_exact=int(row['exact_reference_with_eog']))
    pieces = decisions.dictionary(observed)
    for row in report['rows']:
        raw = b''.join(pieces[i] for i in row['token_ids'] if i != c.END)
        c.require(raw.hex() == row['completion_hex'], 'Output token bytes')
    extra = {str(i): b.hex() for i, b in pieces.items() if str(i) not in known}
    c.require(all(known.get(str(i), b.hex()) == b.hex() for i, b in pieces.items()), 'Token mismatch')
    c.require(free.model_for(name) == (model, model_sha, edited), 'Late source change')
    return dict(arm=name, free_sha256=c.sha(receipt), admission_sha256=c.sha(c.HERE / 'native' / (name + '.json')),
                model_sha256=model_sha, additional_tokens_hex=extra, totals=dict(counts),
                max_edited_error=max(r['max_edited_error'] for r in details.values()), variants=details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=tuple(c.COUNTS))
    name = parser.parse_args().name
    result = analyze(name)
    c.write_new(free.FREE / name / 'predictions.json', result)
    print(name, result['totals'], result['max_edited_error'])
