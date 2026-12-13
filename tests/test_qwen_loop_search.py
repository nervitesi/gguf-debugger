import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import qwen_loop_search as search
from experiments import audit_loop_variants as audit


class LoopSearchTests(unittest.TestCase):
    def test_fixed_grid_contains_all_planned_windows_and_parameters(self):
        configs = search.variants()
        self.assertEqual(len(configs), 16)
        self.assertEqual({c['first'] for c in configs.values()}, {4, 8, 12, 16})
        self.assertEqual({c['iterations'] for c in configs.values()}, {2, 3})
        self.assertEqual({c['mode'] for c in configs.values()}, {'block', 'layer'})
        self.assertEqual({c['momentum'] for c in configs.values()}, {0, 0.3, 0.5})
        for cfg in configs.values():
            expected = 24 + (cfg['last'] - cfg['first'] + 1) * (cfg['iterations'] - 1)
            self.assertEqual(len(audit.schedule(cfg)), expected)

    def test_layer_schedule_repeats_one_layer_before_advancing(self):
        cfg = search.config(8, 10, mode='layer')
        self.assertEqual(audit.schedule(cfg)[8:14], [[8, 0], [8, 1], [9, 0], [9, 1], [10, 0], [10, 1]])
        cfg['mode'] = 'block'
        self.assertEqual(audit.schedule(cfg)[8:14], [[8, 0], [9, 0], [10, 0], [8, 1], [9, 1], [10, 1]])

    def test_native_schedule_and_parameter_validation(self):
        source = r'''
#include "qwen_loop_variants.h"
#include <cassert>
int main() {
    loop_variant_config cfg{8,10,3,1.0f/3,false,"layer",0.3f,0.5f};
    auto slots=loop_variant_schedule(24,cfg);
    assert(slots.size()==30);
    for (int i=0;i<9;++i) {
        assert(slots[8+i].physical==8+i/3);
        assert(slots[8+i].iteration==i%3);
    }
    for (int i=0;i<4;++i) {
        auto bad=cfg;
        if(i==0) bad.mode="invalid";
        if(i==1) bad.anchor=1.1f;
        if(i==2) bad.momentum=-0.1f;
        if(i==3) bad.momentum=1.0f;
        bool rejected=false;
        try {loop_variant_schedule(24,bad);}catch(const std::invalid_argument &){rejected=true;}
        assert(rejected);
    }
}
'''
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            (d / 'test.cpp').write_text(source)
            command = ['/usr/bin/c++', '-std=c++17']
            for folder in ('native', 'vendor/llama.cpp/include', 'vendor/llama.cpp/ggml/include'):
                command.append('-I' + str(search.ROOT / folder))
            subprocess.run(command + [str(d / 'test.cpp'), '-o', str(d / 'test')], check=True, capture_output=True)
            subprocess.run([str(d / 'test')], check=True)

    def test_confirmation_references_and_opposite_rules(self):
        tasks = search.confirmation_tasks()
        self.assertEqual(len(tasks), 12)
        self.assertEqual(len({t['prompt'] for t in tasks}), 12)
        lookup = {t['name']: t for t in tasks}
        for suffix in ('one', 'two'):
            first = lookup['loopcheck_near_first_' + suffix]
            second = lookup['loopcheck_near_second_' + suffix]
            self.assertNotEqual(first['examples'][2]['expected'], second['examples'][2]['expected'])
        self.assertEqual(sum(len(t['examples']) + len(t['stress_examples']) for t in tasks), 120)

    def test_selection_rejects_high_gain_with_many_regressions(self):
        report = {'pairs': [
            {'arm': 'risky', 'backend': 'CPU', 'regressions': 27, 'introduced_unknowns': 0, 'semantic_complete_gains': 5},
            {'arm': 'safe', 'backend': 'CPU', 'regressions': 0, 'introduced_unknowns': 0, 'semantic_complete_gains': 0}],
            'totals': {'dev/CPU/risky': {'complete_functions': 12, 'pass': 100, 'layer_token_evaluations': 100},
                       'dev/CPU/safe': {'complete_functions': 11, 'pass': 95, 'layer_token_evaluations': 100}}}
        ranking = search.rank_variants(report, ('risky', 'safe'))
        self.assertEqual(ranking[0]['arm'], 'safe')

    def test_internal_momentum_and_anchor_reconstruction_rejects_tampering(self):
        cfg = search.config(2, 3, momentum=0.3, anchor=0.75)
        before = np.ones(896, dtype='<f4')
        raw0, mixed0 = before * 3, before * 2
        raw1 = before * 4
        mixed1 = mixed0 + np.float32(0.5) * (raw1 - mixed0) + np.float32(0.3) * (mixed0 - before)
        after = np.float32(0.75) * raw0 + np.float32(0.25) * mixed1
        values = [before, raw0, mixed0, mixed0, mixed0, raw1, mixed1, after, before]
        names = ['variant_input-2', 'variant_raw-3', 'variant_mixed-3', 'variant_output-3',
                 'variant_input-4', 'variant_raw-5', 'variant_mixed-5', 'variant_output-5', 'result_norm']
        events = [{'event': 'state', 'forward': 0, 'position': 0, 'columns': 1,
                   'name': name, 'count': 896, 'offset_bytes': i * 3584} for i, name in enumerate(names)]
        events.append({'event': 'decode', 'forward': 0, 'position': 0, 'tokens': [4]})
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'states'
            path.write_bytes(b''.join(v.tobytes() for v in values))
            checked = audit.audit_states(events, path, cfg)
            self.assertEqual(checked['state_vectors'], 9)
            wrong = {**cfg, 'momentum': 0}
            with self.assertRaises(AssertionError):
                audit.audit_states(events, path, wrong)
            changed = bytearray(path.read_bytes())
            changed[7 * 3584:8 * 3584] = before.tobytes()
            path.write_bytes(changed)
            with self.assertRaises(AssertionError):
                audit.audit_states(events, path, cfg)

    def test_stage_retry_is_refused_before_any_native_call(self):
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            (d / 'protocol.json').write_text(json.dumps({'run_reserve_bytes': 0}))
            (d / 'dev-attempt.json').write_text('{}')
            with patch.object(search, 'verify'), patch.object(search.subprocess, 'run') as native:
                with self.assertRaises(FileExistsError):
                    search.run_stage(d, 'dev')
                native.assert_not_called()

    def test_request_persists_internal_mode_and_momentum_without_weight_changes(self):
        cfg = search.config(8, 10, mode='layer', momentum=0.3)
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            job = search.make_job(d, 'same.gguf', [{'prompt': 'test'}], 'dev', 0, 'variant', cfg, 'CPU')
            request = json.loads(Path(job['request']).read_text())
            self.assertEqual(request['model_file'], 'same.gguf')
            self.assertEqual(request['loop'], cfg)
            self.assertEqual(request['max_new_tokens'], 64)
            self.assertFalse(request['stock'])


if __name__ == '__main__':
    unittest.main()
