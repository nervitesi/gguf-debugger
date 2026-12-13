"""E1 secondary stages. The registered E1 collection and scores are read-only."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments import e1_analysis as analysis, e1_capture as capture
from experiments.e1_audit import binding, read, require, sha, write_new

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAB = Path(os.environ.get('GGUF_DEBUG_DATA_ROOT', REPO)).resolve()
PRIMARY = LAB / 'traces/e1-minimal-pairs/research-v2'
WORK = LAB / 'traces/e1-minimal-pairs/secondary-v2'
PROTECTED = LAB / 'experiments/multiprompt-protection-v154-protocol.json'
REGISTRATION = REPO / capture.REGISTERED
PRIMARY_SHA = '522077a1b213e8113aa1ce04dc5003c458213654b302a83739dbd41560ef9a86'
PROTECTED_SHA = 'ea70cc8e148a240dd587f42fc27064092f323554d11e941dd75c97f0c1b172f4'
ANALYSIS_SHA = '62e9e8edcd6f53614a0a620bbe156d7a4aefb8445afb9d99920d316eb3b771d0'
BASE = LAB / capture.P.BASE_MODEL_REL
BINARY = LAB / capture.TRACE_REL
WIDTH, VOCAB, END = 896, 151936, 151645
COUNTS = {'edit_TC_on_A': (765, 25), 'edit_TC_on_B': (755, 26),
          'edit_T_on_A': (627, 21), 'edit_T_on_B': (619, 22),
          'placebo_on_A': (765, 25), 'placebo_on_B': (755, 26)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def exact(left, right, name):
    def canonical(v):
        return json.dumps(v, sort_keys=True, allow_nan=False)
    require(canonical(left) == canonical(right), 'Mismatch: ' + name)


def variants():
    require(sha(REGISTRATION) == PRIMARY_SHA, 'Registration changed')
    p = read(REGISTRATION)
    path = REPO / p['variants_file']
    require(sha(path) == p['variants_sha256'], 'Variants changed')
    return read(path)['variants']


def verify_primary():
    require(__debug__ and sys.version_info >= (3, 11), 'Use Python 3.12 without -O')
    require(sha(HERE / 'analysis.json') == ANALYSIS_SHA, 'Primary analysis changed')
    report = read(HERE / 'analysis.json')
    require(sha(PRIMARY / 'analysis.json') == report['lab_analysis_sha256'], 'Lab analysis changed')
    require(sha(PRIMARY / 'audit.json') == report['capture_audit']['sha256'], 'Capture audit changed')
    require(sha(PRIMARY / 'protocol.json') == PRIMARY_SHA == sha(REGISTRATION), 'Protocol changed')
    require(sha(BASE) == capture.P.BASE_MODEL_SHA and sha(BINARY) == capture.TRACE_SHA, 'Runtime changed')
    for file, value in read(REGISTRATION)['code_sha256'].items():
        require(sha(REPO / file) == value, 'E1 code changed: ' + file)
    return report


def protected_cases():
    require(sha(PROTECTED) == PROTECTED_SHA, 'V154 manifest changed')
    plan = read(PROTECTED)
    require(Path(plan['base_model']) == BASE, 'Unexpected protected source')
    cases = plan['cases']
    indices = sorted(r['source_row'] for c in cases for r in c['roles'])
    require(len(cases) == 73 and indices == list(range(263)) + list(range(321, 335)),
            'Incomplete protected states')
    for case in cases:
        for ext in ('', '.data.bin', '.logits.bin'):
            path = case['base_on'] + ext
            require(binding(path) == plan['input_bindings'][path], 'Protected recording changed')
    return cases


def source_variants(name):
    """Only the fitting half, always excluding the test-only ceil variants."""
    arm, half = name.split('_on_')
    require(name in COUNTS, 'Unknown arm')
    return [v for v in variants() if v['half'] == half and v['rule'] != 'ceil'
            and (arm != 'edit_T' or v['role'] == 'target')]


def read_trace(path, tensors=True):
    path = Path(path)
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(events[0]['event'] == 'run' and events[-1]['status'] == 'completed', path.name)
    frames = [e for e in events if e['event'] == 'logits']
    z = np.fromfile(str(path) + '.logits.bin', dtype='<f4').reshape(len(frames), VOCAB)
    require(np.isfinite(z).all(), 'Nonfinite logits')
    for i, frame in enumerate(frames):
        require(frame['offset_bytes'] == i * VOCAB * 4 and frame['vocab_size'] == VOCAB, 'Logit offset')
    if not tensors:
        return events, frames, z, None
    data = Path(str(path) + '.data.bin').read_bytes()
    states = {}
    for e in events:
        if e['event'] == 'tensor' and e['name'] == 'result_norm':
            key = e['phase'], e['token_position_end_exclusive'] - 1
            require(key not in states and e['dtype'] == 'f32' and e['captured_bytes'] == 4 * WIDTH
                    and not e['capture_partial'], 'Unexpected result_norm')
            states[key] = np.frombuffer(data, '<f4', WIDTH, e['data_offset_bytes'])
    h = np.stack([states[f['phase'], f['input_position']] for f in frames])
    require(np.isfinite(h).all(), 'Nonfinite states')
    return events, frames, z, h


def array_sha(array):
    return digest(np.ascontiguousarray(array).tobytes())


def code_receipt(names):
    return {name: sha(REPO / name) for name in names}


def verify_code(receipt):
    for name, value in receipt.items():
        require(sha(REPO / name) == value, 'Secondary code changed: ' + name)


def open_table(name):
    data = WORK / 'f64' / (name + '.npz')
    require(sha(data) == read(HERE / 'solutions.json')['arms'][name]['table_sha256'], name + ' table')
    with np.load(data, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}
