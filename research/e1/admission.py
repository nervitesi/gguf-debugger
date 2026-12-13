"""COW export and one-shot native checks, available only after a complete E1 rounding pass."""
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np

from gguf_debugger.f16_readout_rows import preview_f16_readout_rows
from gguf_debugger.f16_readout_rows_cow import export_cow_f16_readout_rows
from gguf_debugger.reader import GGUF

from . import audit_rounding as audit, common as c, free


BASE_SHA = c.capture.P.BASE_MODEL_SHA


def admitted_table(name):
    c.verify_primary()
    result = audit.check_arm(name)
    c.require(result['eligible'] and result['stored_joint_matrix_checked']
              and not result['failed_ids'], 'No complete rounded candidate')
    c.require(result['report_sha256'] == c.sha(c.HERE / 'rounding' / (name + '.json')),
              'Rounding receipt not published')
    table = c.open_table(name)
    stored = np.load(audit.r.OUT / name / 'stored.npy', allow_pickle=False)
    report = c.read(c.HERE / 'rounding' / (name + '.json'))
    audit.inspect_stored(table, stored, report['rows'])
    return table, stored


def compare_bytes(original, candidate, offset, patches):
    """Match the two files at all positions outside the complete declared rows."""
    c.require(not original.samefile(candidate) and candidate.stat().st_nlink == 1
              and original.stat().st_size == candidate.stat().st_size, 'Unexpected clone')
    with original.open('rb') as a, candidate.open('rb') as b:
        def through(stop):
            c.require(a.tell() <= stop <= original.stat().st_size, 'Row overlap or bounds')
            while a.tell() < stop:
                block = a.read(min(2**20, stop - a.tell()))
                c.require(block and block == b.read(len(block)), 'Undeclared change')
        for row, old, new in patches:
            through(offset + row * len(new))
            c.require(len(old) == len(new) and old == a.read(len(old))
                      and new == b.read(len(new)), 'Output row bytes')
        through(original.stat().st_size)


def export(name, table, stored, folder):
    dest = c.WORK / 'models' / name / 'candidate.gguf'
    dest.parent.mkdir(parents=True, exist_ok=False)
    patches, rows = [], []
    for j in np.flatnonzero(table['active']):
        k = int(table['row_ids'][j])
        old = table['old'][j].astype('<f2').tobytes()
        patches.append((k, old, stored[j].tobytes()))
        rows.append(dict(row_id=k, source_row_sha256=c.digest(old), values=stored[j].astype(float).tolist()))
    preview = preview_f16_readout_rows(c.BASE, source_sha256=BASE_SHA, rows=rows)
    c.write_new(folder / 'preview.json', preview)
    receipt = export_cow_f16_readout_rows(c.BASE, dest, source_sha256=BASE_SHA, rows=rows,
                                          expected_sha256=preview['sha256'])
    c.write_new(folder / 'export.json', receipt)
    with GGUF(c.BASE) as model:
        info = model.tensor('output.weight')
        c.require(info['type'] == 'F16' and info['dimensions'] == [c.WIDTH, c.VOCAB], 'Readout layout')
        compare_bytes(c.BASE, dest, info['file_offset'], patches)
    c.require(c.sha(dest) == preview['sha256'] != BASE_SHA and c.sha(c.BASE) == BASE_SHA, 'Model hash')
    return dest, preview


def tasks(name):
    source_ids = list(range(263)) + list(range(321, 335))
    pos = {k: i for i, k in enumerate(source_ids)}
    out = []
    for case in c.protected_cases():
        roles = [(r['frame'], pos.pop(r['source_row'])) for r in case['roles']]
        out.append(dict(id=case['id'], prompt=case['prompt'], backend=case['backend'],
                        replay=case['replay'], base=Path(case['base_on']), roles=roles, protected=True))
    c.require(not pos, 'Incomplete protected states')
    start = len(source_ids)
    hashes = c.read(c.HERE / 'captures.json')['output_sha256']
    for v in c.source_variants(name):
        base = c.PRIMARY / (v['id'] + '-plain.jsonl')
        for suffix in ('', '.data.bin', '.logits.bin'):
            c.require(c.sha(str(base) + suffix) == hashes[base.name + suffix], 'Original capture changed')
        y = v['desired_token_ids_including_EOS']
        roles = [(i, start + i) for i in range(len(y))]
        out.append(dict(id=v['id'], prompt=v['prompt'], backend='CPU', replay=y[:-1],
                        base=base, roles=roles, protected=False))
        start += len(y)
    c.require(start == c.COUNTS[name][0], 'Task mismatch')
    return out


def measure(table, stored, contexts, frames, before, after, hidden):
    """Require the registered drift, teacher margin and preservation of old winners."""
    ids = table['row_ids'][table['active']]
    unedited = np.ones(before.shape[1], bool)
    unedited[ids] = False
    c.require(before[:, unedited].tobytes() == after[:, unedited].tobytes(), 'Other columns changed')
    ctx = np.asarray(contexts)
    h = hidden[frames].astype(float)
    c.require(np.array_equal(h, table['H'][ctx]), 'Mismatched hidden states')
    base = before[frames]
    z = after[frames]
    c.require(np.array_equal(base.argmax(axis=1), table['winner'][ctx]), 'Wrong baseline alignment')
    pred = h @ stored[table['active']].astype(float).T
    error = float(abs(pred - z[:, ids]).max())
    drift = abs(z[:, ids].astype(float) - base[:, ids].astype(float))
    labels = table['labels'][ctx]
    protected = labels < 0
    cross = float(drift[labels[:, None] != ids[None, :]].max(initial=0.))
    c.require(cross <= .001, 'Native off-target drift ' + str(cross))
    best = z.argmax(axis=1)
    c.require(np.array_equal(best[protected], table['winner'][ctx][protected]), 'Protected winner')
    gaps = []
    for i in np.flatnonzero(~protected):
        k = labels[i]
        rival = z[i].copy()
        rival[k] = -np.inf
        gap = float(z[i, k]) - float(rival.max())
        c.require(best[i] == k and gap >= 1., 'Native teacher margin ' + str(gap))
        gaps.append(gap)
    return dict(drift=cross, prediction_error=error, margin=min(gaps, default=None))


def capture(model, task, folder, on, original, report):
    stem = str(len(report['contexts'])).zfill(3) + ('-on' if on else '-off')
    trace, log = folder / (stem + '.jsonl'), folder / (stem + '.log')
    layers = 99 if task['backend'] == 'Metal' else 0
    cmd = c.capture.capture_cmd(c.BINARY, model, task['prompt'], task['replay'], trace)
    cmd[cmd.index('--gpu-layers') + 1] = str(layers)
    if not on:
        k = cmd.index('--filter')
        del cmd[k:k+2]
        cmd[-1] = '--no-trace'
    with log.open('xb') as stream:
        report['native_attempted'] += 1
        subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
    result = c.read_trace(trace, on)
    events, frames, _, _ = result
    h = events[0]
    c.capture.V.expect(h, n_predict=0, ctx_size=512, threads=4, gpu_layers_requested=layers,
                       tracing_enabled=on, replay_token_ids=task['replay'],
                       prompt_token_ids=original[0][0]['prompt_token_ids'])
    c.require(h['source_files'][0]['path'] == str(model) and not h['adapter_files']
              and h['source_files'][0]['stat'] == c.capture.V.stat(model), 'Model binding')
    c.capture.V.expect(events[-1], generated_tokens=0, replayed_tokens=len(task['replay']),
                       requests_skipped_by_event_cap=0, tensor_omissions={},
                       stop_reason='replay_complete' if task['replay'] else 'token_limit')
    c.require(not any(e['event'] in ('debug_edit', 'token', 'error') for e in events), 'Unexpected event')
    c.require(bool([e for e in events if e['event'] == 'tensor']) is on, 'Tracing mode')
    c.require(len(frames) == len(task['replay'])+1, 'Replay length')
    for f, old in zip(frames, original[1], strict=True):
        c.capture.V.expect(f, **{k: old[k] for k in ('phase', 'input_position', 'input_token_id')})
    if layers:
        c.require(b'offloaded 25/25 layers to GPU' in log.read_bytes(), 'Metal not confirmed')
    for p in folder.glob(stem + '.*'):
        report['files'][p.name] = c.sha(p)
    report['native_completed'] += 1
    return result


def run(name):
    folder = c.WORK / 'native' / name
    c.require(not folder.exists(), 'No retry')
    table, stored = admitted_table(name)
    cases = tasks(name)
    c.require(shutil.disk_usage(c.WORK).free > 4 * 2**30, 'Disk space')
    folder.mkdir(parents=True, exist_ok=False)
    mapping = {'primary_sha256': c.PRIMARY_SHA, 'arm': name,
               'original_source_sha256': BASE_SHA, 'original_stat': c.capture.V.stat(c.BASE),
               'code_sha256': c.code_receipt(['research/e1/' + k + '.py' for k in
                                              ('admission', 'audit_rounding', 'common', 'free')] +
                                             ['gguf_debugger/f16_readout_rows.py',
                                              'gguf_debugger/f16_readout_rows_cow.py']),
               'report_sha256': c.sha(c.HERE / 'rounding' / (name + '.json'))}
    c.write_new(folder / 'attempt.json', mapping)
    result = dict(arm=name, primary_sha256=c.PRIMARY_SHA, original_source_sha256=BASE_SHA,
                  attempt_sha256=c.sha(folder / 'attempt.json'), passed=False, contexts=[], files={},
                  native_attempted=0, native_completed=0, maximum_native_drift=0.,
                  unedited_bit_exact=False, off_on_identical=False, minimum_margin=None,
                  protected_states=0, training_states=0, protected_contexts=0, training_contexts=0)
    try:
        model, preview = export(name, table, stored, folder)
        result.update(model_sha256=preview['sha256'], edited_ids=[row['row_id'] for row in preview['rows']],
                      changed_cells=preview['changed_cells'], changed_bytes=preview['changed_bytes'])
        for case in cases:
            result['current_case'] = case['id']
            base = c.read_trace(case['base'])
            on = capture(model, case, folder, True, base, result)
            off = capture(model, case, folder, False, base, result)
            c.require(on[2].tobytes() == off[2].tobytes(), 'Off/on logits differ')
            c.require(on[3].tobytes() == base[3].tobytes(), 'Changed hidden states')
            frame, idx = zip(*case['roles'])
            effect = measure(table, stored, list(idx), list(frame), base[2], on[2], on[3])
            result['maximum_native_drift'] = max(effect['drift'], result['maximum_native_drift'])
            if effect['margin'] is not None:
                m = result['minimum_margin']
                result['minimum_margin'] = min(m, effect['margin']) if m is not None else effect['margin']
            label = 'protected' if case['protected'] else 'training'
            result[label + '_contexts'] += 1
            result[label + '_states'] += len(idx)
            result['contexts'].append(dict(id=case['id'], backend=case['backend'], group=label,
                                           positions=len(idx), **effect))
            if len(result['contexts']) % 10 == 0:
                print(name, len(result['contexts']), '/', len(cases), flush=True)
        for key, value in result['files'].items():
            c.require(c.sha(folder / key) == value, 'Native output changed')
        c.require(c.sha(model) == result['model_sha256'] and mapping['original_stat'] == c.capture.V.stat(c.BASE),
                  'Source or result changed')
        c.verify_primary()
        c.verify_code(mapping['code_sha256'])
        c.require(c.sha(folder / 'attempt.json') == result['attempt_sha256'], 'Attempt changed')
        c.require(tasks(name) == cases, 'Input changed')
        del result['current_case']
        result.update(unedited_bit_exact=True, off_on_identical=True)
        free.require_admission(name, dict(result, passed=True))
        result['passed'] = True
    except Exception as exc:
        result['failure'] = type(exc).__name__ + ' ' + str(exc)
        raise
    finally:
        c.write_new(folder / 'admission.json', result)
        print(name, 'passed', result['passed'], 'completed', result['native_completed'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=tuple(c.COUNTS))
    run(parser.parse_args().arm)
