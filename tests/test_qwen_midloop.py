import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from experiments import audit_qwen_midloop as audit
from experiments import qwen_midloop as study


class MidloopTests(unittest.TestCase):
    def native_fixture(self, directory):
        path = Path(directory) / 'cached.jsonl'
        events = [{'event': 'run', 'prompt_token_ids': [1]},
                  {'event': 'prediction', 'argmax': 0, 'is_eog': False,
                   'piece_bytes': [32, 120], 'offset_bytes': 0, 'input_position': 0},
                  {'event': 'summary', 'status': 'completed', 'prediction_rows': 1,
                   'completion': ' x', 'stop_reason': 'token_limit',
                   'decode_calls': 1, 'forward_input_tokens': 1}]
        path.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
        Path(str(path) + '.logits.bin').write_bytes(np.zeros(151936, dtype='<f4').tobytes())
        Path(str(path) + '.states.bin').write_bytes(b'')
        path.with_suffix('.log').write_text('completed fixture')
        return path

    def test_large_stress_input_is_retained_for_independent_scoring(self):
        with tempfile.TemporaryDirectory() as name:
            path = self.native_fixture(name)
            task = {'prefix': 'def f(x):\n    return', 'name': 'f', 'arguments': ['x'],
                    'examples': [{'arguments': [2**80], 'expected': 2**80}]}
            record = study.inspect(path, task, False)
            self.assertEqual(record['evaluation'][0]['status'], 'unsupported')
            self.assertEqual(audit.score(task, record['completion']), ['pass'])

    def test_cached_native_output_is_read_without_repeating_native_process(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            path = self.native_fixture(d)
            task = {'prefix': 'def f(x):\n    return', 'name': 'f', 'arguments': ['x'],
                    'examples': [{'arguments': [3], 'expected': 3}]}
            job = {'name': 'cached', 'output': str(path), 'task_index': 0, 'kind': 'free',
                   'arm': 'stock', 'backend': 'CPU', 'cached': True}
            (d / 'protocol.json').write_text(json.dumps({'reserve_bytes': 0, 'tasks': [task], 'jobs': [job]}))
            with patch.object(study, 'verify'), patch.object(study.subprocess, 'run') as native:
                study.run(d)
                native.assert_not_called()
            result = json.loads((d / 'results.json').read_text())
            self.assertEqual(result['native_attempted'], 0)
            self.assertEqual(result['native_completed'], 0)
            self.assertEqual(result['cached_completed'], 1)

    def test_freeze_binds_candidate_and_reuses_base_pilot_task_definitions(self):
        with tempfile.TemporaryDirectory() as name:
            d = Path(name) / 'freeze'
            study.freeze(d)
            protocol = json.loads((d / 'protocol.json').read_text())
            source = json.loads(study.SOURCE.read_text())
            self.assertEqual(protocol['model_sha256'], source['model_sha256'])
            self.assertEqual(len(protocol['tasks']), 16)
            self.assertEqual(len(protocol['jobs']), 170)
            self.assertEqual(sum(j['kind'] == 'replay' for j in protocol['jobs']), 10)
            self.assertFalse((d / 'attempt.json').exists())

    def test_schedule_shares_middle_weights_and_keeps_distinct_slots(self):
        source = r'''
#include "qwen_midloop.h"
#include <cassert>
int main() {
    auto one = midloop_schedule(24, {10, 13, 1, 1.0f, false});
    assert(one.size() == 24);
    auto two = midloop_schedule(24, {10, 13, 2, 0.5f, false});
    assert(two.size() == 28);
    for (int i = 0; i < 10; ++i) assert(two[i].physical == i);
    for (int i = 0; i < 4; ++i) {
        assert(two[10+i].physical == 10+i && two[10+i].iteration == 0);
        assert(two[14+i].physical == 10+i && two[14+i].iteration == 1);
    }
    for (int i = 18; i < 28; ++i) assert(two[i].physical == i-4);
    for (auto config : {midloop_config{0, 3, 2, 1, false}, {10, 23, 2, 1, false},
                        {10, 13, 0, 1, false}, {10, 13, 5, 1, false},
                        {10, 13, 2, 0, false}, {10, 13, 2, 1.1f, false},
                        {10, 13, 1, 0.5f, false}, {10, 13, 1, 1, true}}) {
        bool rejected = false;
        try { midloop_schedule(24, config); } catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    }
}
'''
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            (path / 'test.cpp').write_text(source)
            subprocess.run(['/usr/bin/c++', '-std=c++17', '-I' + str(study.ROOT / 'native'),
                            '-I' + str(study.ROOT / 'vendor/llama.cpp/include'),
                            '-I' + str(study.ROOT / 'vendor/llama.cpp/ggml/include'),
                            str(path / 'test.cpp'), '-o', str(path / 'test')], check=True, capture_output=True)
            subprocess.run([str(path / 'test')], check=True)

    def test_sham_and_damped_requests_use_same_model_and_positions(self):
        task = {'prompt': 'test'}
        plain = study.request('model.gguf', task, 'stock', 'CPU')
        loop = study.request('model.gguf', task, 'damped2', 'Metal', [1, 2])
        self.assertEqual(plain['model_file'], loop['model_file'])
        self.assertEqual(loop['loop'], {'first': 10, 'last': 13, 'iterations': 2, 'mixing': 0.5, 'sham': False})
        self.assertEqual(loop['replay_token_ids'], [1, 2])
        self.assertEqual(loop['max_new_tokens'], plain['max_new_tokens'])

    def test_independent_semantics_strict_types_and_syntax(self):
        task = {'prefix': 'def f(x):\n    return', 'name': 'f', 'arguments': ['x'],
                'examples': [{'arguments': [0], 'expected': True}], 'stress_examples': []}
        self.assertEqual(audit.score(task, ' x == 0'), ['pass'])
        self.assertEqual(audit.score(task, ' 1'), ['fail'])
        self.assertEqual(audit.score(task, ' (x'), ['fail'])

    def test_independent_semantics_does_not_execute_unsupported_calls(self):
        task = {'prefix': 'def f(x):\n    return', 'name': 'f', 'arguments': ['x'],
                'examples': [{'arguments': [0], 'expected': 0}], 'stress_examples': []}
        self.assertEqual(audit.score(task, ' eval("x")'), ['unknown'])

    def test_paired_counts_include_regressions_outside_improved_targets(self):
        result = audit.paired(['pass'] * 27 + ['fail'] * 5, ['fail'] * 27 + ['pass'] * 5)
        self.assertEqual(result['gains'], 5)
        self.assertEqual(result['regressions'], 27)

    def test_input_chain_and_residual_audit_rejects_modified_capture(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'states.bin'
            before = np.ones(896, dtype='<f4')
            body = before * 3
            after = before * 2
            arrays = [before, body, after, after, body, after + (body - after) / 2]
            path.write_bytes(b''.join(a.tobytes() for a in arrays))
            forward = {'event': 'decode', 'forward': 0, 'position': 0, 'tokens': [4]}
            events = []
            for index, (label, slot) in enumerate([('input', 10), ('raw', 13), ('output', 13),
                                                   ('input', 14), ('raw', 17), ('output', 17)]):
                events.append({'event': 'state', 'name': f'midloop_{label}-{slot}', 'forward': 0,
                               'position': 0, 'columns': 1, 'count': 896, 'offset_bytes': index * 3584})
            events.append(forward)
            result = audit.audit_states(events, path, {'iterations': 2, 'mixing': 0.5, 'sham': False}, 1)
            self.assertEqual(result['state_vectors'], 6)
            changed = bytearray(path.read_bytes())
            changed[2 * 3584:3 * 3584] = before.tobytes()
            path.write_bytes(changed)
            with self.assertRaises(AssertionError):
                audit.audit_states(events, path, {'iterations': 2, 'mixing': 0.5, 'sham': False}, 1)

    def test_manifest_validation_rejects_deleted_or_modified_file(self):
        from experiments.response_trajectory_study import bind
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'output'
            path.write_text('original')
            bindings = bind([path])
            audit.verify_outputs(bindings)
            path.write_text('changed')
            with self.assertRaises(AssertionError):
                audit.verify_outputs(bindings)

    def test_native_retry_is_refused_before_any_new_process(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            (d / 'protocol.json').write_text(json.dumps({'reserve_bytes': 0, 'jobs': []}))
            (d / 'attempt.json').write_text('{}')
            with patch.object(study, 'verify'), patch.object(study.subprocess, 'run') as native:
                with self.assertRaises(FileExistsError):
                    study.run(d)
                native.assert_not_called()


if __name__ == '__main__':
    unittest.main()
