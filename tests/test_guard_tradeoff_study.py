import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments import guard_tradeoff_study as study
from experiments.audit_guard_tradeoff import response_changes, verify_backend


class GuardTradeoffTests(unittest.TestCase):
    def fixture(self):
        groups = {'old_fresh_eval': [{'name': 'lost'}, {'name': 'untouched'}]}
        rows = []
        for task in ('lost', 'untouched'):
            for backend in ('CPU', 'Metal'):
                old = [1, 2, 3]
                new = [1, 2, 4] if task == 'lost' and backend == 'CPU' else old
                rows.append({'task': task, 'group': 'old_fresh_eval', 'backend': backend,
                    'token_ids': new, 'incumbent_record': {'token_ids': old},
                    'source_record': {'token_ids': [1, 2, 5]}})
        return {'groups': groups}, {'known': rows}, {'EVERY_v88_correct_example_lost': [{'task': 'lost', 'backend': 'CPU'}]}

    def test_every_lost_task_both_backends_with_unchanged_control_never_becomes_fit_data(self):
        p, raw, a = self.fixture(); tracks = study.select(p, raw, a)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([t['task']['name'] for t in tracks], ['lost', 'lost'])
        self.assertEqual([t['identical_old_new_control'] for t in tracks], [False, True])
        self.assertEqual([len(t['lost_examples']) for t in tracks], [1, 0])
        for t in tracks:
            self.assertEqual((t['token_a'], t['token_b']), (3, 4))
            self.assertEqual(t['replay_token_ids'], [1, 2])
            self.assertFalse(t['future_fit_eligible']); self.assertFalse(t['complete_response_for_fit'])

    def test_counterfactual_source_and_length_only_choices_and_overlong_prefix_refused(self):
        p, raw, a = self.fixture(); raw['known'][0]['source_record']['token_ids'] = [9, 2, 5]
        with self.assertRaisesRegex(ValueError, 'actually visited'): study.select(p, raw, a)
        p, raw, a = self.fixture(); raw['known'][0]['token_ids'] = [1, 2, 3, 4]
        with self.assertRaisesRegex(ValueError, 'Length-only'): study.select(p, raw, a)
        p, raw, a = self.fixture()
        for row in raw['known']:
            row['source_record']['token_ids'] = [1] * 17
            row['incumbent_record']['token_ids'] = [1] * 17
            row['token_ids'] = [1] * 16 + [2]
        with self.assertRaisesRegex(ValueError, 'never truncate'): study.select(p, raw, a)

    def test_factor_response_changes_and_physical_rounding_are_separate(self):
        old = {'factors': [{'target': 1, 'response': 2., 'unrounded_gap_contribution': 3.},
                           {'target': 2, 'response': 4., 'unrounded_gap_contribution': -1.}],
               'actual_stored_F32_sum': 2.01, 'stored_F32_rounding_residual': .01}
        new = {'factors': [{'target': 1, 'response': -2., 'unrounded_gap_contribution': -3.},
                           {'target': 2, 'response': 5., 'unrounded_gap_contribution': 2.}],
               'actual_stored_F32_sum': -.98, 'stored_F32_rounding_residual': .02}
        report = response_changes(old, new)
        self.assertAlmostEqual(report['actual_stored_gap_effect_change'], -2.99)
        self.assertAlmostEqual(report['F32_rounding_effect_change'], .01)
        self.assertEqual([v['gap_effect_change'] for v in report['factors']], [-6., 3.])
        self.assertFalse(report['individual_factor_interventions_verified'])
        new['actual_stored_F32_sum'] += .1
        with self.assertRaises(AssertionError): response_changes(old, new)

    def test_existing_results_refuse_native_or_MCP_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'protocol.json').write_text('{}'); (root / 'results.json').write_text('{}')
            with mock.patch.object(study, 'verify'), mock.patch.object(study, 'native') as native, mock.patch.object(study, 'stdio_client') as mcp:
                with self.assertRaisesRegex(ValueError, 'restart'): asyncio.run(study.run(root))
            native.assert_not_called(); mcp.assert_not_called()

    def test_Metal_requires_actual_tensor_buffers_and_full_offload_log_not_just_a_label(self):
        names = ('ffn_inp-23', 'ffn_swiglu-23', 'l_out-23')
        events = [{'event': 'tensor', 'name': n, 'buffer_backend': 'MTL0'} for n in names]
        run = {'tracing_enabled': True, 'backend_selection': 'offload_requested; see tensor.buffer_backend and runtime logs', 'gpu_layers_requested': 99}
        verify_backend(run, events, 'Metal', 'load_tensors: offloaded 25/25 layers to GPU')
        with self.assertRaises(AssertionError): verify_backend(run, events, 'Metal', 'no layer offload proof')
        events[0]['buffer_backend'] = 'CPU'
        with self.assertRaises(AssertionError): verify_backend(run, events, 'Metal', 'offloaded 25/25 layers to GPU')
        for e in events: e['buffer_backend'] = 'CPU'
        verify_backend({'tracing_enabled': True, 'backend_selection': 'CPU', 'gpu_layers_requested': 0}, events, 'CPU', '')
