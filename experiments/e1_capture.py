"""E1 v2 execution stages.

  protocol OUT.json   write the pre-registration (variants, code, binaries, model, constants)
  freeze RUN_DIR      bind the pre-registration to a new run directory; no native process
  run RUN_DIR         ONE attempt: teacher-forced captures on the base model, CPU,
                      80 plain + 80 one-shot prompts; refuses retries
  audit RUN_DIR       reconstruct every capture and validate the native receipts
  analyze RUN_DIR     revalidate audit, then evaluate (numpy, no native process)

Capture flags are exactly those of experiments/padding_circuit_diagnostic.capture
(V150). Nothing is written inside the repository except OUT.json.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__:
    from . import e1_analysis as A, e1_audit as V, e1_minimal_pairs as P
else:
    sys.path.insert(0, str(HERE))
    import e1_analysis as A
    import e1_audit as V
    import e1_minimal_pairs as P

TRACE_REL = 'build/bin/gguf-trace'
TRACE_SHA = 'b80b62d4669f76259b00f15dd9a51a0c1985497bfd807164f520c06093147746'
TOKENIZER_SHA = '90928218b72c7d097b0183f0877e41e8811964390ed4f2f9f5d456b6be780985'
PROTECTED_REL = 'traces/multiprompt-source/research-v150-source/inputs.npz'
LOGIT_ROW_BYTES = 151936 * 4
RESERVE = 1024 ** 3 + 64 * 1024 ** 2
METHOD = 'E1_minimal_pairs_readout_transfer_preregistration_v2'
REGISTERED = 'experiments/e1-minimal-pairs-protocol-v2.json'
CODE = ['experiments/e1_minimal_pairs.py', 'experiments/e1_analysis.py', 'experiments/e1_capture.py',
        'experiments/e1_audit.py', 'tests/test_e1_minimal_pairs.py', 'tests/test_e1_decision.py',
        'tests/test_e1_capture.py']
sha = V.sha
stat = V.stat


def capture_cmd(binary, model, prompt, replay, out):
    cmd = [str(binary), '--model', str(model), '--prompt', prompt, '--output', str(out), '--n-predict', '0',
           '--ctx-size', '512', '--threads', '4', '--gpu-layers', '0', '--save-logits', '--no-replay-compare',
           '--max-events', '64', '--max-tensor-bytes', '4096', '--max-total-bytes', '262144', '--filter', 'result_norm']
    for t in replay:
        cmd += ['--replay-token', str(t)]
    return cmd + ['--save-tensor-data']


def protocol(out_json, repo, data_root):
    repo, root = Path(repo), Path(data_root)
    vpath = repo / 'experiments/e1-minimal-pairs-variants.json'
    ppath = repo / 'experiments/e1-minimal-pairs-preparation.json'
    prep = json.loads(ppath.read_text())
    V.expect(prep, variants_file_sha256=sha(vpath), model_forward_passes=0,
             total_variants=80, held_out_pairs_total=32)
    V.require(all(v['within_preregistered_margin'] for v in prep['feasibility'].values()),
              'Insufficient space for placebo directions')
    V.require(not prep['tokenization_problems'] and not prep['oracle_checks']['failures'],
              'Invalid preparation')
    variants = json.loads(vpath.read_text())['variants']
    frames = sum(len(v['desired_token_ids_including_EOS']) for v in variants)
    with np.load(root / PROTECTED_REL, allow_pickle=False) as z:
        protected_rows = int((z['target_token_ids'] == -1).sum())
    doc = {
        'method': METHOD,
        'question': 'Does a readout edit fitted on some surface variants of a Python rule transfer to unseen variants while respecting the rule-contingent control of each minimal pair?',
        'hypothesis': 'edit_TC increases held-out pair consistency over both the base and a norm-matched null-space placebo within the registered control limits.',
        'alternative_excluded': 'Token boosting (targets fixed together with broken controls) and incidental side effects of perturbing the same rows.',
        'variants_file': str(vpath.relative_to(repo)), 'variants_sha256': sha(vpath),
        'preparation_file': str(ppath.relative_to(repo)), 'preparation_sha256': sha(ppath),
        'folds': json.loads(vpath.read_text())['folds'], 'fold_seed': P.FOLD_SEED,
        'base_model': P.BASE_MODEL_REL, 'base_model_sha256': P.BASE_MODEL_SHA,
        'gguf_trace_sha256': TRACE_SHA, 'tokenizer_sha256': TOKENIZER_SHA,
        'protected_source': PROTECTED_REL, 'protected_source_sha256': sha(root / PROTECTED_REL), 'protected_rows': protected_rows,
        'arms': {'base': 'unedited head', 'edit_TC': 'one joint V150-style solve on targets and controls of the training half plus the 277 protected states',
                 'edit_T': 'same solve on targets only (current practice)', 'placebo': 'per-row random directions in the null space of the edit_TC constraints, norms matched, seeds 0..4',
                 'in_context': 'base head on one-shot prompts whose worked example comes from the other half'},
        'constants': {'margin': A.MARGIN, 'rcond': A.RCOND, 'residual': A.RESIDUAL, 'row_norm_cap': A.ROW_NORM_CAP,
                      'placebo_seeds': list(A.PLACEBO_SEEDS), 'alpha': A.ALPHA, 'max_break_rate': A.MAX_BREAK_RATE,
                      'null_space_margin': P.NULL_SPACE_MARGIN},
        'primary_endpoint': 'Held-out pair consistency under teacher forcing, computed exactly from captured final states and the base F16 head (F64 arithmetic): 32 pairs, 16 trunc/floor and 16 tie_first/tie_second.',
        'decision': {'infeasible_contrast_fit': 'either edit_TC fit fails the V150 gates for this design',
                     'rule_evidence': 'one-sided exact McNemar vs base AND placebo (any seed counts for placebo), plus one-sided sign tests of net changes grouped by family and name_set against each reference, all p < 0.05. Exclude ties. Require eligible controls and no control_regression. Exploratory, correlated groups.',
                     'control_regression': 'break rate > 0.10 across ALL initially greedy paired controls or loss of ANY initially greedy ceil test-only control',
                     'inconclusive': 'incomplete data, no at-risk paired controls or insufficient evidence against either comparator'},
        'secondary': ['per-family results', 'fork-token accuracy', 'edit_T control-break rate across initially greedy controls',
                      'in_context pair consistency', 'free generations (CPU, budget 64) of held-out variants for base, edit_TC, edit_T and placebo seed 0 after guarded F16 rounding and COW export with the existing V151 tools; reported, not part of the decision'],
        'capture': {'backend': 'CPU', 'flags': capture_cmd('<gguf-trace>', '<model>', '<prompt>', [], '<out>')[3:],
                    'native_captures': 2 * len(variants), 'expected_files': 10 * len(variants),
                    'frames': 2 * frames, 'max_selected_logit_error': V.MAX_LOGIT_ERROR,
                    'audit': 'SHA/stat for JSONL, logits, tensor data, log and NPZ. Rebuild F32 states and int64 labels, check selected logits against F16 weights, recheck all evidence before publishing.',
                    'teacher_forcing': 'replay = desired tokens without the final EOS; frames = len(desired)',
                    'frame_state_rule': 'each logits event takes the most recent result_norm tensor event'},
        'storage_estimate_bytes': {'logits_plain_plus_in_context': 2 * frames * LOGIT_ROW_BYTES, 'reserve': RESERVE},
        'order': ['commit and push this pre-registration', 'freeze', 'run once', 'audit', 'analyze', 'publish E1 verdict separately'],
        'rules': ['no retry after a native failure', 'no variant, fold, constant or arm change after freeze', 'E1 consumes no Fresh24 results and supplies no edits to the independent V134/V142/V151 comparison', 'no promotion'],
        'model_forward_passes_so_far': 0,
        'code_sha256': {f: sha(repo / f) for f in CODE}}
    V.write_new(Path(out_json), doc)
    print(json.dumps({k: doc[k] for k in ('variants_sha256', 'storage_estimate_bytes', 'code_sha256')}, indent=1))


def verify_bindings(proto, repo, root):
    """The registered v2 file anchors the entire protocol, including code and decisions."""
    if not __debug__:
        raise RuntimeError('E1 requires Python without -O')
    V.require(proto == V.read(repo / REGISTERED), 'Unregistered protocol')
    V.expect(proto, method=METHOD, base_model=P.BASE_MODEL_REL, base_model_sha256=P.BASE_MODEL_SHA,
             gguf_trace_sha256=TRACE_SHA, tokenizer_sha256=TOKENIZER_SHA,
             variants_file='experiments/e1-minimal-pairs-variants.json',
             preparation_file='experiments/e1-minimal-pairs-preparation.json',
             protected_source=PROTECTED_REL, protected_rows=P.PROTECTED_INHERITED,
             fold_seed=P.FOLD_SEED, folds=P.fold_partition())
    V.require(set(proto['code_sha256']) == set(CODE), 'Incomplete code bindings')
    for f in CODE:
        V.require((repo / f).resolve() == (HERE.parent / f).resolve() and sha(repo / f) == proto['code_sha256'][f],
                  f'Code differs from the running E1 implementation: {f}')
    for file, key in ((repo / proto['variants_file'], 'variants_sha256'),
                      (repo / proto['preparation_file'], 'preparation_sha256'),
                      (root / P.BASE_MODEL_REL, 'base_model_sha256'),
                      (root / TRACE_REL, 'gguf_trace_sha256'),
                      (root / P.TOKENIZER_REL, 'tokenizer_sha256'),
                      (root / PROTECTED_REL, 'protected_source_sha256')):
        V.require(sha(file) == proto[key], f'Input SHA mismatch: {key}')
    prepared = V.read(repo / proto['preparation_file'])
    V.expect(prepared, variants_file_sha256=proto['variants_sha256'], total_variants=80,
             held_out_pairs_total=32, model_forward_passes=0, base_model_sha256=P.BASE_MODEL_SHA,
             tokenizer_binary_sha256=TOKENIZER_SHA)
    data = V.read(repo / proto['variants_file'])
    V.expect(data, folds=P.fold_partition(), fold_seed=P.FOLD_SEED)
    variants = data['variants']
    V.require(len(variants) == len({v['id'] for v in variants}) == 80, 'Expected 80 distinct variants')
    authored, _ = P.build_variants()
    for v, source in zip(variants, authored, strict=True):
        V.expect(v, **source)
        labels = v['desired_token_ids_including_EOS']
        V.require(labels and labels[-1] == P.EOS and labels == v['in_context_desired_token_ids_including_EOS'],
                  'Invalid replay targets')
    count = 2 * len(variants)
    frames = 2 * sum(len(v['desired_token_ids_including_EOS']) for v in variants)
    V.expect(proto['capture'], native_captures=count, expected_files=5 * count, frames=frames,
             max_selected_logit_error=V.MAX_LOGIT_ERROR)
    return variants


def verify_freeze(d, repo, root):
    proto = V.read(d / 'protocol.json')
    V.require(sha(d / 'protocol.json') == sha(repo / REGISTERED), 'Protocol differs from registration')
    variants = verify_bindings(proto, repo, root)
    V.expect(V.read(d / 'freeze.json'), protocol_sha256=sha(d / 'protocol.json'),
             expected_captures=2 * len(variants), directory=str(d))
    return proto, variants


def freeze(run_dir, proto_json, repo, data_root):
    d, repo, root = Path(run_dir).resolve(), Path(repo).resolve(), Path(data_root).resolve()
    source = Path(proto_json)
    V.require(sha(source) == sha(repo / REGISTERED), 'Freeze requires the registered v2 file')
    variants = verify_bindings(V.read(source), repo, root)
    d.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, d / 'protocol.json')
    V.require(sha(d / 'protocol.json') == sha(repo / REGISTERED), 'Protocol changed while freezing')
    V.write_new(d / 'freeze.json', {'protocol_sha256': sha(d / 'protocol.json'),
                                    'expected_captures': 2 * len(variants), 'directory': str(d),
                                    'free_bytes': shutil.disk_usage(d).free})
    print('FROZEN E1 / no native process')


def frame_states(path):
    events = [json.loads(l) for l in Path(path).read_text().splitlines()]
    head = events[0]
    V.expect(head, data_file=Path(path).name + '.data.bin')
    data = (Path(path).parent / head['data_file']).read_bytes()
    last, states = None, []
    for e in events:
        if e['event'] == 'tensor' and e['name'] == 'result_norm':
            V.expect(e, capture_partial=False, captured_bytes=3584)
            last = e
        elif e['event'] == 'logits':
            V.require(last is not None, 'Missing activation before logits')
            states.append(np.frombuffer(data[last['data_offset_bytes']:last['data_offset_bytes'] + 3584], dtype='<f4').copy())
            last = None
    V.expect(events[-1], status='completed', tensor_omissions={})
    return head, np.vstack(states)


def run(run_dir, repo, data_root):
    d, repo, root = Path(run_dir).resolve(), Path(repo).resolve(), Path(data_root).resolve()
    if any((d / f).exists() for f in ('attempt.json', 'results.json', 'captures', 'audit.json', 'analysis.json')):
        raise ValueError('Refuse E1 capture retry')
    proto, variants = verify_freeze(d, repo, root)
    need = sum(proto['storage_estimate_bytes'].values())
    if shutil.disk_usage(d).free < need:
        raise ValueError(f'Insufficient storage BEFORE any native attempt: need {need} bytes')
    attempt = {'protocol_sha256': sha(d / 'protocol.json'), 'freeze_sha256': sha(d / 'freeze.json'),
               'expected_captures': 2 * len(variants)}
    V.write_new(d / 'attempt.json', attempt)
    results = {'status': 'running', 'native_attempted': 0, 'native_completed': 0, 'outputs': {},
               'protocol_sha256': attempt['protocol_sha256'], 'attempt_sha256': sha(d / 'attempt.json')}
    try:
        (d / 'captures').mkdir()
        for v in variants:
            for mode, prompt_key, ids_key in (('plain', 'prompt', 'prompt_token_ids'),
                                              ('in_context', 'in_context_prompt', 'in_context_prompt_token_ids')):
                desired = v['desired_token_ids_including_EOS']
                paths = V.files(d, f"{v['id']}-{mode}")
                out, _, _, log_path, cache = paths
                V.require(all(not p.exists() and not p.is_symlink() for p in paths), 'Output already present')
                with log_path.open('xb') as log:
                    results['native_attempted'] += 1
                    subprocess.run(capture_cmd(root / TRACE_REL, root / P.BASE_MODEL_REL, v[prompt_key],
                                               desired[:-1], out), stdout=log, stderr=log, check=True, timeout=300)
                header, H = frame_states(out)
                V.expect(header, prompt_token_ids=v[ids_key], replay_token_ids=desired[:-1],
                         n_predict=0, gpu_layers_requested=0)
                V.require(H.shape == (len(desired), P.WIDTH) and np.isfinite(H).all(), 'Invalid state matrix')
                with cache.open('xb') as stream:
                    np.savez(stream, H=H, labels=np.asarray(desired, dtype='<i8'))
                results['native_completed'] += 1
                for f in paths:
                    results['outputs'][str(f)] = V.binding(f)
                if results['native_completed'] % 10 == 0:
                    print('Captured', results['native_completed'], flush=True)
        V.require(V.read(d / 'attempt.json') == attempt, 'Attempt changed during collection')
        verify_freeze(d, repo, root)
        results['status'] = 'completed'
    except Exception as exc:
        results.update(status='failed_no_retry', failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        V.write_new(d / 'results.json', results)


def verified_data(d, repo, root):
    proto, variants = verify_freeze(d, repo, root)
    identity = {name: V.binding(d / (name + '.json')) for name in ('protocol', 'freeze', 'attempt', 'results')}
    registered, results = V.check_run(d, 2 * len(variants))
    V.require(registered == proto, 'Protocol changed during validation')
    head = A.Head(root / P.BASE_MODEL_REL)
    check, arrays, stems = V.reconstruct(d, variants, root / P.BASE_MODEL_REL, head, results)
    V.expect(check, captures=proto['capture']['native_captures'], frames=proto['capture']['frames'],
             files=proto['capture']['expected_files'])
    check['receipts'] = identity

    def recheck():
        for name, value in identity.items():
            V.require(V.binding(d / (name + '.json')) == value, 'E1 receipt changed: ' + name)
        V.verify_outputs(d, stems, results['outputs'])
        verify_bindings(proto, repo, root)

    return check, variants, arrays, head, recheck


def audit(run_dir, repo, data_root):
    d, repo, root = Path(run_dir).resolve(), Path(repo).resolve(), Path(data_root).resolve()
    V.require(not (d / 'audit.json').exists(), 'Refuse audit overwrite')
    report, _, _, _, recheck = verified_data(d, repo, root)
    recheck()
    V.write_new(d / 'audit.json', report)
    print('AUDITED', report['captures'], 'captures,', report['frames'], 'frames')


def analyze(run_dir, repo, data_root):
    d, repo, root = Path(run_dir).resolve(), Path(repo).resolve(), Path(data_root).resolve()
    V.require(not (d / 'analysis.json').exists(), 'Refuse analysis overwrite')
    audit_path = d / 'audit.json'
    audit_binding = V.binding(audit_path)
    checked, variants, arrays, head, recheck = verified_data(d, repo, root)
    V.require(V.read(audit_path) == checked, 'Audit belongs to different evidence')
    with np.load(root / PROTECTED_REL, allow_pickle=False) as z:
        protected = z['result_norm'][z['target_token_ids'] == -1]
    V.require(protected.shape == (P.PROTECTED_INHERITED, P.WIDTH) and np.isfinite(protected).all(),
              'Invalid protected states')
    # Only independently reconstructed vectors reach the fit. NPZs were verified byte for byte.
    recheck()
    V.require(V.binding(audit_path) == audit_binding, 'Audit changed before analysis')
    report = A.run_analysis(head, variants, arrays['plain'], protected, arrays['in_context'])
    report['capture_audit'] = audit_binding
    report['protocol_sha256'] = checked['receipts']['protocol']['sha256']
    recheck()
    V.require(V.binding(audit_path) == audit_binding, 'Audit changed during analysis')
    A.save_report(report, d / 'analysis.json')
    print(json.dumps(report['verdict'], indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['protocol', 'freeze', 'run', 'audit', 'analyze'])
    parser.add_argument('target')
    parser.add_argument('--protocol-json', default=str(HERE.parent / REGISTERED))
    parser.add_argument('--repo', default=str(HERE.parent))
    parser.add_argument('--data-root', default=str(HERE.parent))
    a = parser.parse_args()
    if a.stage == 'protocol':
        protocol(a.target, a.repo, a.data_root)
    elif a.stage == 'freeze':
        freeze(a.target, a.protocol_json, a.repo, a.data_root)
    else:
        globals()[a.stage](a.target, a.repo, a.data_root)
