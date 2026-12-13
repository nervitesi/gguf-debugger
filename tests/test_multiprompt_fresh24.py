import copy
import json
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import multiprompt_fresh24 as study
from experiments.audit_multiprompt_fresh24 import compare_case, finite_gates, shared_rows
from experiments import audit_multiprompt_fresh24 as auditor
from experiments.response_trajectory_study import bind


def synthetic_tasks():
    conditions = ['full_return'] * 12 + ['conditioned_stop'] * 2 + ['conditioned_continue'] * 2
    return [{'name': 'synthetic' + str(i), 'condition': c, 'role': 'fresh24_permanently_NEVERFIT',
             'prefix': 'prefix', 'partial_expression': '', 'evaluation_prefix': 'prefix',
             'prompt': 'synthetic fixture, never a model prompt', 'prompt_token_ids': [3],
             'examples': [{}] * 8, 'stress_examples': [{}] * 2, 'arguments': []}
            for i, c in enumerate(conditions)]


class Fresh24CriteriaTests(unittest.TestCase):
    def test_complete_cohort_and_strata_required(self):
        tasks = synthetic_tasks()
        study.validate_tasks(tasks)
        for mutate in (lambda t: t.pop(), lambda t: t[0].update(role='fit_allowed'),
                       lambda t: t[0].update(evaluation_prefix='wrong'),
                       lambda t: t[0].update(stress_examples=[])):
            wrong = copy.deepcopy(tasks); mutate(wrong)
            with self.assertRaises(ValueError):
                study.validate_tasks(wrong)

    def test_preopening_source_gate_blocks_even_freeze_directory_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'not-created'
            with patch.object(study, 'source_evidence', return_value={'all_source_gates_pass': False}), patch.object(study, 'free_record') as native:
                with self.assertRaisesRegex(ValueError, 'unopened'):
                    study.freeze(d)
                native.assert_not_called()
            self.assertFalse(d.exists())

    def test_remaining_budget_includes_all_unstarted_groups(self):
        base, old, new = [study.remaining_reserve(g) for g in study.GROUPS]
        self.assertEqual(base - old, 32 * 64 * 151936 * 4)
        self.assertEqual(old - new, 32 * 64 * 151936 * 4)
        self.assertEqual(new, 32 * 64 * 151936 * 4 + 1024**3 + 64 * 1024**2)
        with self.assertRaises(ValueError):
            study.remaining_reserve('choose_another_candidate')

    def compare(self, before, after, condition='full_return', old_eog=True, new_eog=True, old_success=False, new_success=True):
        return compare_case(condition, before, after, old_eog, new_eog, old_success, new_success)

    def test_termination_and_given_prefix_are_not_new_semantic_gains(self):
        good = ['pass'] * 10
        r = self.compare(good, good, old_eog=False)
        self.assertEqual(r['termination_only_gains'], 1)
        self.assertEqual(r['full_semantic_complete_gains'], 0)
        self.assertEqual(self.compare(['fail']*10, good, condition='conditioned_continue')['full_semantic_complete_gains'], 0)
        self.assertEqual(self.compare(['unknown']*10, good)['full_semantic_complete_gains'], 0)

    def test_stress_failure_cutoff_and_unknown_cannot_be_hidden(self):
        good = ['pass'] * 10
        failed = good[:-1] + ['fail']
        self.assertEqual(self.compare(failed, good)['full_semantic_complete_gains'], 1)
        self.assertEqual(self.compare(failed, good, new_eog=False)['full_semantic_complete_gains'], 0)
        r = self.compare(good, failed)
        self.assertEqual(r['regressions'], 1); self.assertEqual(r['full_complete_losses'], 1)
        self.assertEqual(self.compare(['fail']*10, ['unknown']*10)['introduced_unknowns'], 10)
        self.assertEqual(self.compare(good, good, condition='conditioned_stop', old_success=True, new_success=False)['provided_condition_losses'], 1)
        with self.assertRaises(ValueError):
            self.compare(['pass'] * 8, ['pass'] * 8)

    def test_quality_requires_gain_against_both_controls_on_both_backends(self):
        pairs, work = self.gate_fixture()
        self.assertTrue(finite_gates(pairs, work)['finite_quality_pass'])
        pairs['Metal']['incumbent']['full_semantic_complete_gains'] = 0
        self.assertFalse(finite_gates(pairs, work)['finite_quality_pass'])
        self.assertFalse(finite_gates(pairs, work)['finite_efficiency_pass'])

    def gate_fixture(self):
        pairs = {b: {g: Counter(full_semantic_complete_gains=1) for g in ('base', 'incumbent')}
                 for b in ('CPU', 'Metal')}
        work = {b: {g: {'forward_input_tokens': 100, 'decode_calls': 50}
                    for g in study.GROUPS} for b in ('CPU', 'Metal')}
        return pairs, work

    def test_efficiency_counts_both_work_metrics_and_requires_strict_gain(self):
        pairs, work = self.gate_fixture()
        self.assertFalse(finite_gates(pairs, work)['finite_efficiency_pass'])
        for b in ('CPU', 'Metal'):
            work[b]['candidate']['decode_calls'] = 49
        self.assertTrue(finite_gates(pairs, work)['finite_efficiency_pass'])
        work['Metal']['candidate']['forward_input_tokens'] = 101
        self.assertFalse(finite_gates(pairs, work)['finite_efficiency_pass'])
        work['Metal']['candidate']['forward_input_tokens'] = -1
        with self.assertRaises(ValueError):
            finite_gates(pairs, work)

    def test_example_gain_cannot_cancel_regression_against_either_control(self):
        pairs, work = self.gate_fixture()
        pairs['CPU']['base'].update(gains=99, regressions=1)
        self.assertFalse(finite_gates(pairs, work)['finite_quality_pass'])
        pairs['CPU']['base']['regressions'] = 0
        pairs['CPU']['incumbent']['introduced_unknowns'] = 1
        self.assertFalse(finite_gates(pairs, work)['finite_quality_pass'])

    def test_shared_history_includes_first_divergent_decision(self):
        self.assertEqual(shared_rows([2, 3, 4], [2, 3, 8]), 3)
        self.assertEqual(shared_rows([7], [8, 9]), 1)
        self.assertEqual(shared_rows([2, 3], [2, 3, 4]), 2)
        with self.assertRaises(ValueError):
            shared_rows([], [1])


class Fresh24SchedulerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()
        self.p = {'tasks': synthetic_tasks(), 'groups_order': list(study.GROUPS), 'backends_order': list(study.BACKENDS),
                  'models': {g: '/synthetic-no-model/' + g for g in study.GROUPS},
                  'model_sha256': study.HASHES,
                  'edited_rows_vs_candidate': {'base': [4], 'incumbent': [4]},
                  'cohort_directory': str(self.d / 'synthetic-cohort'),
                  'remaining_disk_reserve': {g: study.remaining_reserve(g) for g in study.GROUPS}}
        cohort = self.d / 'synthetic-cohort'; cohort.mkdir()
        (cohort / 'tasks.json').write_text(json.dumps(self.p['tasks']))
        (cohort / 'protocol.json').write_text(json.dumps({'tasks_file': str(cohort / 'tasks.json')}))
        (self.d / 'protocol.json').write_text(json.dumps(self.p))
        stack = ExitStack(); self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch.object(study, 'verify'))
        stack.enter_context(patch.object(study, 'require_source_gates'))
        self.disk = stack.enter_context(patch.object(study.shutil, 'disk_usage', return_value=type('Usage', (), {'free': 10**12})()))
        self.native = stack.enter_context(patch.object(study, 'free_record', side_effect=self.fake_free))
        stack.enter_context(patch.object(study, 'greedy', return_value=(1, None)))
        self.assess = stack.enter_context(patch.object(study, 'assess', return_value={'synthetic': True}))
        stack.enter_context(patch.object(study, 'trace', return_value=([{'prompt_token_ids': [3], 'replay_token_ids': [], 'batch_size': 64}], [], b'')))

    def fake_free(self, d, name, *args):
        path = d / (name + '.jsonl')
        path.write_text('synthetic scheduler fixture; not native execution')
        Path(str(path) + '.logits.bin').write_bytes(b'unit')
        path.with_suffix('.log').write_text('synthetic')
        return {'trace': str(path), 'token_ids': [151645], 'completion': '',
                'completion_hex': '', 'stop_reason': 'eog'}

    def test_fixed_order_all96_synthetic_calls_once_and_no_retries(self):
        with self.assertRaisesRegex(ValueError, 'Predecessor'):
            study.run_group(self.d, 'candidate')
        self.native.assert_not_called()
        for label in study.GROUPS:
            study.run_group(self.d, label)
            self.assertTrue((self.d / (label + '-completion.json')).is_file())
            with self.assertRaisesRegex(ValueError, 'retry'):
                study.run_group(self.d, label)
        self.assertEqual(self.native.call_count, 96)
        names = [c.args[1].split('-')[0] for c in self.native.call_args_list]
        self.assertEqual(names, ['base'] * 32 + ['incumbent'] * 32 + ['candidate'] * 32)

    def test_storage_failure_has_no_attempt_and_can_be_rechecked(self):
        self.disk.return_value = type('Usage', (), {'free': 1})()
        with self.assertRaisesRegex(ValueError, 'BEFORE'):
            study.run_group(self.d, 'base')
        self.native.assert_not_called()
        self.assertFalse((self.d / 'base-attempt.json').exists())
        self.disk.return_value = type('Usage', (), {'free': 10**12})()
        study.run_group(self.d, 'base')
        self.assertEqual(self.native.call_count, 32)

    def test_failed_native_attempt_cannot_be_replayed_from_cache(self):
        self.native.side_effect = RuntimeError('injected, no real native execution')
        with self.assertRaises(RuntimeError):
            study.run_group(self.d, 'base')
        self.assertEqual(json.loads((self.d / 'base-results.json').read_text())['status'], 'failed_no_retry')
        with self.assertRaisesRegex(ValueError, 'retry'):
            study.run_group(self.d, 'base')
        self.assertEqual(self.native.call_count, 1)

    def test_completed_metadata_tamper_rejected_before_next_group(self):
        study.run_group(self.d, 'base')
        path = self.d / 'base-results.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'SHA/stat'):
            study.run_group(self.d, 'incumbent')
        self.assertEqual(self.native.call_count, 32)
        self.assertFalse((self.d / 'incumbent-attempt.json').exists())

    def test_identical_cached_bytes_with_changed_inode_rejected(self):
        study.run_group(self.d, 'base')
        path = self.d / 'base-00-CPU.jsonl.logits.bin'
        content = path.read_bytes(); path.unlink(); path.write_bytes(content)
        with self.assertRaisesRegex(ValueError, 'SHA/stat'):
            study.run_group(self.d, 'incumbent')
        self.assertEqual(self.native.call_count, 32)

    def test_completion_from_different_protocol_rejected(self):
        study.run_group(self.d, 'base')
        path = self.d / 'base-completion.json'
        c = json.loads(path.read_text()); c['protocol_sha256'] = '0' * 64
        path.write_text(json.dumps(c))
        with self.assertRaisesRegex(ValueError, 'different protocol'):
            study.run_group(self.d, 'incumbent')
        self.assertFalse((self.d / 'incumbent-attempt.json').exists())

    def test_omitted_cached_sidecar_rejected_even_with_rebound_result(self):
        study.run_group(self.d, 'base')
        path = self.d / 'base-results.json'
        r = json.loads(path.read_text())
        r['output_bindings'].pop(next(iter(r['output_bindings'])))
        path.write_text(json.dumps(r))
        completion_path = self.d / 'base-completion.json'
        completion = json.loads(completion_path.read_text())
        completion['result_binding'] = bind([path])
        completion_path.write_text(json.dumps(completion))
        with self.assertRaisesRegex(ValueError, 'sidecar'):
            study.run_group(self.d, 'incumbent')
        self.assertEqual(self.native.call_count, 32)
        self.assertFalse((self.d / 'incumbent-attempt.json').exists())

    def audit_fixture(self):
        # Synthetic scheduler/auditor wiring only: neither native inference nor
        # actual fresh24 tasks/oracles are executed in this fixture.
        metrics = {'condition_primary_success': 1, 'primary_pass': 8}
        self.assess.return_value = {'quality': {'flags': ['pass'] * 8, 'stress_flags': ['pass'] * 2},
                                   'metrics': metrics}
        for label in study.GROUPS:
            study.run_group(self.d, label)
        logits = np.zeros(151936, dtype='<f4'); logits[151645] = 5.
        def synthetic_trace(path):
            header = {'prompt_token_ids': [3], 'n_predict': 64, 'replay_token_ids': [],
                      'ctx_size': 512, 'threads': 4, 'batch_size': 64, 'ubatch_size': 64,
                      'compare_prefill_logits': False, 'interactive': False, 'adapter_files': [],
                      'tracing_enabled': False, 'gpu_layers_requested': 99 if 'Metal' in path else 0}
            # Same values for every key used in MATCHED_CONFIG on these fixtures.
            return [header], [{'phase': 'prefill', 'input_position': 0, 'input_token_id': 3}], logits.tobytes()
        return metrics, synthetic_trace

    def test_synthetic_whole_audit_pass_does_not_imply_quality_or_efficiency(self):
        metrics, fake_trace = self.audit_fixture()
        with patch.object(auditor, 'verify'), patch.object(auditor, 'greedy', return_value=(1, None)), patch.object(auditor, 'trace', side_effect=fake_trace), patch.object(auditor, 'independent_assessment', return_value=(['pass'] * 10, metrics)), patch.object(auditor, 'metal_offload_logged', return_value=True):
            auditor.audit(self.d)
        report = json.loads((self.d / 'audit.json').read_text())
        self.assertEqual(len(report['all_outcomes']), 96)
        self.assertEqual(len(report['all_comparisons']), 64)
        self.assertFalse(report['finite_quality_pass'])
        self.assertFalse(report['finite_efficiency_pass'])
        self.assertFalse(report['general_promotion'])

    def test_independent_audit_rejects_bad_cached_metrics_even_if_rebound(self):
        metrics, fake_trace = self.audit_fixture()
        path = self.d / 'candidate-results.json'
        r = json.loads(path.read_text()); r['cases'][0]['assessment']['metrics']['primary_pass'] = 99
        path.write_text(json.dumps(r))
        completion_path = self.d / 'candidate-completion.json'
        completion = json.loads(completion_path.read_text())
        completion['result_binding'] = bind([path])
        completion_path.write_text(json.dumps(completion))
        with patch.object(auditor, 'verify'), patch.object(auditor, 'greedy', return_value=(1, None)), patch.object(auditor, 'trace', side_effect=fake_trace), patch.object(auditor, 'independent_assessment', return_value=(['pass'] * 10, metrics)), patch.object(auditor, 'metal_offload_logged', return_value=True):
            with self.assertRaises(AssertionError):
                auditor.audit(self.d)
        self.assertFalse((self.d / 'audit.json').exists())

    def test_streamed_audit_rechecks_files_after_initial_greedy_validation(self):
        metrics, fake_trace = self.audit_fixture()
        seen = [0]
        def mutate_during_comparison(path):
            if Path(path).name == 'base-00-CPU.jsonl':
                seen[0] += 1
                if seen[0] == 2:
                    Path(path + '.logits.bin').write_bytes(b'late')
            return fake_trace(path)
        with patch.object(auditor, 'verify'), patch.object(auditor, 'greedy', return_value=(1, None)), patch.object(auditor, 'trace', side_effect=mutate_during_comparison), patch.object(auditor, 'independent_assessment', return_value=(['pass'] * 10, metrics)), patch.object(auditor, 'metal_offload_logged', return_value=True):
            with self.assertRaises(AssertionError):
                auditor.audit(self.d)
        self.assertEqual(seen[0], 2)
        self.assertFalse((self.d / 'audit.json').exists())


if __name__ == '__main__':
    unittest.main()
