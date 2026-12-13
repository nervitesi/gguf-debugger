"""E1 secondary CPU generations. Register, collect once, then audit separately."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from . import common as c
from .score import grade, totals


FREE = c.WORK / 'free'
PLAN = c.HERE / 'free-plan.json'
ARMS = ('base', *c.COUNTS, 'in_context')
BUDGET = 64
FILES = ('common.py', 'free.py', 'score.py', 'secondary.md')
SOURCES = ['research/e1/' + x for x in FILES] + ['tests/test_e1_free.py']
FLAGS = ['--n-predict', '64', '--ctx-size', '512', '--threads', '4', '--gpu-layers', '0',
         '--save-logits', '--no-replay-compare', '--max-events', '128', '--max-tensor-bytes', '65536',
         '--max-total-bytes', '1048576', '--no-trace']


def cohort(name):
    c.require(name in ARMS, 'Arm')
    return [v for v in c.variants() if name not in c.COUNTS or v['half'] != name[-1]]


def free_plan():
    return dict(primary_sha256=c.PRIMARY_SHA, primary_analysis_sha256=c.ANALYSIS_SHA,
                captures_sha256=c.sha(c.HERE / 'captures.json'), model_sha256=c.capture.P.BASE_MODEL_SHA,
                binary_sha256=c.capture.TRACE_SHA, flags=FLAGS, code_sha256=c.code_receipt(SOURCES),
                attempted_once=True, requires_edited_arm_admission=True,
                groups={group: [v['id'] for v in cohort(group)] for group in ARMS},
                exploratory_only=['in_context'], maximum_registered=320, additional_exploratory=80,
                scoring='All supplied primary and stress examples, strict types, unsupported is unknown. '
                        'Single extracted return plus EOG. Reference token equality is a separate metric.')


def require_admission(name, admission):
    rows = c.COUNTS[name][0] - 277
    c.require(admission['arm'] == name and admission['passed'] is True
              and admission['primary_sha256'] == c.PRIMARY_SHA
              and admission['original_source_sha256'] == c.capture.P.BASE_MODEL_SHA
              and admission['protected_states'] == 277 and admission['protected_contexts'] == 73
              and admission['training_states'] == rows
              and admission['training_contexts'] == len(c.source_variants(name))
              and admission['native_completed'] == 2 * (73 + len(c.source_variants(name)))
              and admission['native_attempted'] == admission['native_completed']
              and admission['maximum_native_drift'] <= .001
              and admission['unedited_bit_exact'] is True and admission['off_on_identical'] is True,
              'No complete native validation')
    if not name.startswith('placebo'):
        c.require(admission['minimum_margin'] >= 1., 'Native teacher margin')


def model_for(name):
    c.verify_primary()
    c.exact(c.read(PLAN), free_plan(), 'Free generation plan')
    if name not in c.COUNTS:
        return c.BASE, c.capture.P.BASE_MODEL_SHA, []
    permit = c.HERE / 'native' / (name + '.json')
    receipt = c.read(permit)
    c.require(c.sha(permit) == c.sha(c.WORK / 'native' / name / 'admission.json'),
              'Admission receipt mismatch')
    require_admission(name, receipt)
    model = c.WORK / 'models' / name / 'candidate.gguf'
    digest = c.sha(model)
    c.require(receipt['model_sha256'] == digest != c.capture.P.BASE_MODEL_SHA,
              'Candidate identity mismatch')
    ids = receipt['edited_ids']
    c.exact(ids, c.read(c.HERE / 'solutions.json')['arms'][name]['active_ids'], 'Edited columns')
    return model, digest, ids


def expected_paths(v):
    return [v['id'] + ext for ext in ('.jsonl', '.jsonl.logits.bin', '.log')]


def run(name):
    folder = FREE / name
    c.require(not folder.exists(), 'Refuse free-generation retry')
    model, model_sha, _ = model_for(name)
    tasks = cohort(name)
    count = len(tasks)
    if name != 'base':
        c.require(c.sha(FREE / 'base/report.json') == c.sha(c.HERE / 'free/base.json'),
                  'Base must be audited and published first')
    c.require(shutil.disk_usage(c.WORK).free > 2**30 + count * (BUDGET * c.VOCAB * 4 + 2**20),
              'Storage before attempt')
    folder.mkdir(parents=True, exist_ok=False)
    c.write_new(folder / 'attempt.json', dict(arm=name, plan_sha256=c.sha(PLAN), model_sha256=model_sha,
                                             model_stat=c.binding(model)['stat'], count=count))
    result = dict(arm=name, attempt_sha256=c.sha(folder / 'attempt.json'),
                  native_attempted=0, native_completed=0, outputs={}, status='incomplete')
    try:
        for v in tasks:
            trace, logits, log = [folder / x for x in expected_paths(v)]
            c.require(not any(p.exists() or p.is_symlink() for p in (trace, logits, log)), 'Existing output')
            prompt = v['in_context_prompt' if name == 'in_context' else 'prompt']
            cmd = [str(c.BINARY), '--model', str(model), '--prompt', prompt, '--output', str(trace), *FLAGS]
            with log.open('xb') as stream:
                result['native_attempted'] += 1
                subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
            for path in (trace, logits, log):
                result['outputs'][path.name] = c.binding(path)
            last = json.loads(trace.read_bytes().splitlines()[-1])
            c.require(last['status'] == 'completed' and last['stop_reason'] in ('eog', 'token_limit'),
                      'Unexpected native termination')
            result['native_completed'] += 1
            if result['native_completed'] % 10 == 0:
                print(name, result['native_completed'], '/', count, flush=True)
        c.require(model_for(name)[:2] == (model, model_sha), 'Model changed')
        result['status'] = 'completed'
    finally:
        c.write_new(folder / 'results.json', result)


def matched(a, b):
    """Include the decision at the first differing token, never its consequences."""
    length = min(len(a), len(b))
    return next((i + 1 for i in range(length) if a[i] != b[i]), length)


def common_logits(left, right, rows, edited):
    c.require(rows > 0 and left.shape[1] == right.shape[1] and rows <= min(len(left), len(right)),
              'Common length')
    difference = left[:rows].view('<u4') != right[:rows].view('<u4')
    if edited:
        difference[:, edited] = False
    return int(np.count_nonzero(difference))


def decode(path, model, prompt):
    events, frames, z, _ = c.read_trace(path, tensors=False)
    h, end = events[0], events[-1]
    expected = dict(model=str(model), prompt_token_ids=prompt, backend_selection='CPU', threads=4,
                    batch_size=64, ctx_size=512, gpu_layers_requested=0, n_predict=BUDGET,
                    replay_token_ids=[], adapter_files=[], tracing_enabled=False, sampling='greedy_argmax')
    c.capture.V.expect(h, **expected)
    c.require(h['source_files'][0]['stat'] == c.capture.V.stat(model), 'Source mismatch')
    tokens = [e for e in events if e['event'] == 'token']
    ids = [t['token_id'] for t in tokens]
    n = len(ids)
    c.require(1 <= n <= BUDGET and n == len(frames) == end['generated_tokens']
              and ids == z.argmax(axis=1).tolist(), 'Invalid argmax or token count')
    ended = end['stop_reason'] == 'eog'
    c.require(ended or (end['stop_reason'] == 'token_limit' and n == BUDGET), 'Cutoff')
    c.capture.V.expect(events[-2]['evaluation'], prefill_tokens=len(prompt), decode_tokens=n-1, tracing=False)
    for i, (frame, token) in enumerate(zip(frames, tokens)):
        c.capture.V.expect(frame, phase='decode' if i else 'prefill', input_position=len(prompt)-1+i,
                           input_token_id=ids[i-1] if i else prompt[-1])
        c.capture.V.expect(token, position=len(prompt)+i, is_eog=ended and i == n-1)
        c.require(token['logit'] == float(z[i, ids[i]]), 'Recorded token logit')
    raw = b''.join(bytes(t['piece_bytes']) for t in tokens if not t['is_eog'])
    c.require(bool(h['run_id']), 'Missing run ID')
    return ids, raw, end['stop_reason'], z, h['run_id']


def comparison(v, name, z, ids, edited, baseline, captured):
    if name in c.COUNTS:
        other = FREE / 'base'
        stem = v['id'] + '.jsonl'
        reference = baseline['outputs']
        base_line = other / stem
        other_ids = [t['token_id'] for t in map(json.loads, base_line.read_bytes().splitlines())
                     if t['event'] == 'token']
        for filename in expected_paths(v):
            c.require(c.binding(other / filename) == reference[filename], 'Base output changed')
    else:
        suffix = 'in_context' if name == 'in_context' else 'plain'
        stem = v['id'] + '-' + suffix + '.jsonl'
        other = c.PRIMARY
        other_ids = v['desired_token_ids_including_EOS']
        for filename in (stem, stem + '.logits.bin'):
            c.require(c.sha(other / filename) == captured[filename], 'Primary output changed')
    before = np.fromfile(other / (stem + '.logits.bin'), '<f4').reshape(len(other_ids), c.VOCAB)
    common = matched(other_ids, ids)
    changed = common_logits(before, z, common, edited)
    index = common - 1
    split = None
    if other_ids[index] != ids[index]:
        old = int(before[index].argmax())
        new = ids[index]
        split = dict(step_1based=common, reference_id=other_ids[index], previous_argmax=old,
                     actual_id=new, score_previous_minus_new=[
                         float(q[index, old])-float(q[index, new]) for q in (before, z)])
    return dict(reference='base_free' if edited else 'forced_reference', shared_rows=common,
                unedited_words_different=changed, split=split)


def audit(name):
    """Read the recorded bytes again, independently of collection."""
    folder = FREE / name
    model, model_sha, edited = model_for(name)
    tasks = cohort(name)
    attempt = c.read(folder / 'attempt.json')
    result = c.read(folder / 'results.json')
    c.capture.V.expect(attempt, arm=name, count=len(tasks), plan_sha256=c.sha(PLAN),
                       model_sha256=model_sha, model_stat=c.binding(model)['stat'])
    c.capture.V.expect(result, arm=name, status='completed', attempt_sha256=c.sha(folder / 'attempt.json'),
                       native_attempted=len(tasks), native_completed=len(tasks))
    paths = {path for v in tasks for path in expected_paths(v)}
    c.require(set(result['outputs']) == paths, 'Output inventory')
    baseline = c.read(FREE / 'base/results.json') if edited else None
    captured = c.read(c.HERE / 'captures.json')['output_sha256']
    rows, seen = [], set()
    for v in tasks:
        for path in expected_paths(v):
            c.require(c.binding(folder / path) == result['outputs'][path], 'Capture changed')
        prompt = v['in_context_prompt_token_ids' if name == 'in_context' else 'prompt_token_ids']
        ids, raw, stop, z, run_id = decode(folder / expected_paths(v)[0], model, prompt)
        c.require(run_id not in seen, 'Duplicate run')
        seen.add(run_id)
        comparison_row = comparison(v, name, z, ids, edited, baseline, captured)
        txt = raw.decode('utf-8', errors='replace')
        exact = ids == v['desired_token_ids_including_EOS'] and raw == v['reference'].encode() and stop == 'eog'
        cost = dict(forward_input_tokens=len(prompt)+len(ids)-1,
                    decode_calls=(len(prompt)+63)//64 + len(ids)-1)
        rows.append(dict(id=v['id'], token_ids=ids, completion=txt, completion_hex=raw.hex(), stop=stop,
                         exact_reference_with_eog=exact, work=cost, comparison=comparison_row,
                         assessment=grade(v, txt, stop == 'eog')))
    for path in paths:
        c.require(c.binding(folder / path) == result['outputs'][path], 'Late capture change')
    c.require(model_for(name) == (model, model_sha, edited), 'Late source change')
    differences = sum(x['comparison']['unedited_words_different'] for x in rows)
    report = dict(arm=name, exploratory=name == 'in_context', model_sha256=model_sha,
                  plan_sha256=c.sha(PLAN), attempt_sha256=result['attempt_sha256'],
                  lab_results_sha256=c.sha(folder / 'results.json'), attempted=result['native_attempted'],
                  completed=len(rows), edited_ids=edited, totals=totals(rows),
                  common_input_rows=sum(x['comparison']['shared_rows'] for x in rows),
                  unedited_words_different=differences,
                  output_sha256={k: v['sha256'] for k, v in result['outputs'].items()}, rows=rows)
    c.require(differences == 0, 'Logits differ outside registered edits on identical inputs')
    c.write_new(folder / 'report.json', report)
    print(name, c.sha(folder / 'report.json'), report['totals'], 'common', report['common_input_rows'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'run', 'audit'])
    parser.add_argument('group', nargs='?', choices=ARMS)
    args = parser.parse_args()
    if args.stage == 'freeze':
        c.verify_primary()
        c.require(not FREE.exists(), 'No new registration after a free attempt')
        c.write_new(PLAN, free_plan())
        print(c.sha(PLAN))
    else:
        c.require(args.group in ARMS, 'Specify a registered group')
        (run if args.stage == 'run' else audit)(args.group)
