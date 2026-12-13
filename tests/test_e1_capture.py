"""E1 receipts and replay reconstruction, with deterministic native-format fixtures."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import e1_capture as C
from experiments import e1_audit as V


class FixtureHead:
    def __init__(self, path):
        self.path = path

    def rows(self, ids):
        rows = np.zeros((*ids.shape, V.WIDTH), dtype='<f8')
        rows[..., 0] = ids == 0
        return rows


def replace_json(path, **changes):
    path.write_text(json.dumps({**V.read(path), **changes}))


class CaptureTests(unittest.TestCase):
    """Two captures, with one and two prefill batches. Only native execution and input data are stubbed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        self.run = root / 'run'
        self.args = (self.run, root, root)
        self.model = root / C.P.BASE_MODEL_REL
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b'fixture')
        protected = root / C.PROTECTED_REL
        protected.parent.mkdir(parents=True)
        np.savez(protected, target_token_ids=np.full(277, -1), result_norm=np.zeros((277, V.WIDTH), '<f4'))
        self.proto = root / C.REGISTERED
        self.proto.parent.mkdir()
        V.write_new(self.proto, {'storage_estimate_bytes': {'reserve': 1},
                                 'capture': {'native_captures': 2, 'expected_files': 10, 'frames': 4}})
        self.variant = {'id': 'case', 'prompt': 'plain', 'in_context_prompt': 'example',
                        'prompt_token_ids': [1, 2], 'in_context_prompt_token_ids': list(range(65)),
                        'desired_token_ids_including_EOS': [41, V.EOS],
                        'in_context_desired_token_ids_including_EOS': [41, V.EOS]}
        self.start(patch.object(C, 'verify_bindings', return_value=[self.variant]))
        self.start(patch.object(C.A, 'Head', FixtureHead))
        self.native = self.start(patch.object(C.subprocess, 'run', side_effect=self.emit))
        self.fit = self.start(patch.object(C.A, 'run_analysis', return_value={'verdict': {'fixture': True}}))
        self.start(patch('builtins.print'))
        C.freeze(self.run, self.proto, root, root)
        self.results = self.run / 'results.json'
        self.trace, self.logits, self.data, self.log, self.cache = V.files(self.run, 'case-plain')

    def start(self, obj):
        self.addCleanup(obj.stop)
        return obj.start()

    def emit(self, cmd, stdout, **kwargs):
        trace = Path(cmd[cmd.index('--output') + 1])
        mode = cmd[cmd.index('--prompt') + 1]
        ids = self.variant['prompt_token_ids' if mode == 'plain' else 'in_context_prompt_token_ids']
        n = len(ids)
        batches = (n + 63) // 64
        data_name, logit_name = trace.name + '.data.bin', trace.name + '.logits.bin'
        model = str(self.model)
        events = [dict(event='run', backend_selection='CPU', model=model, source_file=model, run_id=mode,
                       source_files=[dict(path=model, size_bytes=self.model.stat().st_size, stat=V.stat(self.model))],
                       prompt_token_count=n, prompt_token_ids=ids, replay_token_ids=[41],
                       filters=['result_norm'], save_tensor_data=True, data_file=data_name, logits_file=logit_name,
                       batch_size=64, ctx_size=512, threads=4, gpu_layers_requested=0, n_predict=0,
                       interactive=False, adapter_files=[], tracing_enabled=True, sampling='fixed_tokens',
                       eos_token_id=V.EOS, tensor_data_byte_order='little', full_model_execution=True)]
        states = np.zeros((batches + 1, V.WIDTH), dtype='<f4')
        states[:, 0] = np.arange(batches + 1) + 1
        z = np.zeros((2, V.VOCAB), dtype='<f4')
        z[:, 0] = states[-2:, 0]
        for j in range(len(states)):
            phase = 'decode' if j == batches else 'prefill'
            events.append(dict(event='tensor', name='result_norm', phase=phase, dtype='f32',
                               shape=[V.WIDTH, 1, 1, 1], data_file=data_name, run_id=mode,
                               decode_position=n if j == batches else None, event_index=j,
                               data_offset_bytes=j * V.WIDTH * 4, captured_bytes=V.WIDTH * 4, capture_partial=False))
            if j >= batches - 1:
                f = j - batches + 1
                events.append(dict(event='logits', phase=phase, offset_bytes=f * V.VOCAB * 4,
                                   vocab_size=V.VOCAB, input_position=n - 1 + f,
                                   input_token_id=41 if f else ids[-1]))
        events.append(dict(event='measurement', activation_sidecar_bytes=states.nbytes, logits_sidecar_bytes=z.nbytes,
                           evaluation=dict(prefill_tokens=n, decode_tokens=1, tracing=True)))
        events.append(dict(event='summary', status='completed', stop_reason='replay_complete', generated_tokens=0,
                           replayed_tokens=1, tensor_events=len(states), tensor_omissions={},
                           captured_bytes=states.nbytes, persisted_bytes=states.nbytes))
        trace.write_text(''.join(json.dumps(e) + '\n' for e in events))
        states.tofile(trace.parent / data_name)
        z.tofile(trace.parent / logit_name)
        stdout.write(b'fixture log\n')

    def rebind(self, *files):
        outputs = V.read(self.results)['outputs']
        outputs.update({str(f): V.binding(f) for f in files})
        replace_json(self.results, outputs=outputs)

    def rejected(self, stage=C.audit, reason='.+'):
        with self.assertRaisesRegex(ValueError, reason):
            stage(*self.args)
        self.fit.assert_not_called()
        self.assertFalse((self.run / 'analysis.json').exists())

    def test_valid_capture_requires_own_audit_before_analysis(self):
        C.run(*self.args)
        self.assertEqual(self.native.call_count, 2)
        self.assertEqual(len(V.read(self.results)['outputs']), 10)
        self.rejected(C.analyze, 'audit.json')
        C.audit(*self.args)
        self.assertEqual(V.read(self.run / 'audit.json')['frames'], 4)
        C.analyze(*self.args)
        self.fit.assert_called_once()
        np.testing.assert_array_equal(self.fit.call_args.args[4]['case'][0][:, 0], [2, 3])
        self.assertEqual(V.read(self.run / 'analysis.json')['capture_audit'], V.binding(self.run / 'audit.json'))
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            C.analyze(*self.args)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            C.audit(*self.args)
        with self.assertRaisesRegex(ValueError, 'retry'):
            C.run(*self.args)
        self.assertEqual(self.native.call_count, 2)

    def test_failed_attempt_cannot_be_retried(self):
        self.native.side_effect = RuntimeError('interrupted')
        with self.assertRaises(RuntimeError):
            C.run(*self.args)
        self.assertEqual(V.read(self.results)['status'], 'failed_no_retry')
        with self.assertRaisesRegex(ValueError, 'retry'):
            C.run(*self.args)
        self.assertEqual(self.native.call_count, 1)
        self.rejected()

    def test_invalid_freeze_prevents_any_attempt(self):
        replace_json(self.run / 'freeze.json', protocol_sha256='invalid')
        with self.assertRaisesRegex(ValueError, 'protocol_sha256'):
            C.run(*self.args)
        self.native.assert_not_called()
        self.assertFalse((self.run / 'attempt.json').exists())

    def test_unregistered_protocol_before_freeze(self):
        other = self.root / 'other.json'
        V.write_new(other, {'capture': {'native_captures': 0}})
        with self.assertRaisesRegex(ValueError, 'registered'):
            C.freeze(self.root / 'second', other, self.root, self.root)
        self.assertFalse((self.root / 'second').exists())

    def test_zero_completed_with_fake_audit_is_rejected(self):
        C.run(*self.args)
        V.write_new(self.run / 'audit.json', {'status': 'verified_native_captures'})
        replace_json(self.results, native_attempted=0, native_completed=0, outputs={})
        self.rejected(C.analyze, 'native_attempted')
        replace_json(self.results, native_attempted=2)
        self.rejected(C.analyze, 'native_completed')

    def test_attempt_bound_to_this_freeze_and_protocol(self):
        C.run(*self.args)
        attempt = self.run / 'attempt.json'
        old = V.read(attempt)
        for key in ('protocol_sha256', 'freeze_sha256'):
            replace_json(attempt, **{key: 'invalid'})
            self.rejected(reason=key)
            replace_json(attempt, **old)
        replace_json(self.results, attempt_sha256='invalid')
        self.rejected(reason='attempt_sha256')

    def test_missing_extra_and_unbound_files(self):
        C.run(*self.args)
        outputs = V.read(self.results)['outputs']
        for f in (self.trace, self.logits, self.data, self.log, self.cache):
            replace_json(self.results, outputs={k: v for k, v in outputs.items() if k != str(f)})
            self.rejected(reason='manifest')
        replace_json(self.results, outputs=outputs)
        extra = self.run / 'captures' / 'another.npz'
        extra.write_bytes(b'unexpected')
        self.rejected(reason='extra')
        extra.unlink()
        self.trace.unlink()
        self.rejected(reason='Missing')

    def test_npz_modified_after_independent_audit(self):
        C.run(*self.args)
        C.audit(*self.args)
        self.cache.write_bytes(b'changed')
        self.rejected(C.analyze, 'SHA/stat')

    def test_new_inode_even_with_identical_bytes(self):
        C.run(*self.args)
        other = self.run / 'replacement'
        other.write_bytes(self.cache.read_bytes())
        other.replace(self.cache)
        self.rejected(reason='SHA/stat')

    def test_npz_changed_even_with_rewritten_hashes(self):
        C.run(*self.args)
        with np.load(self.cache) as f:
            states, ids = f['H'], f['labels']
        for array, labels in ((states + 1, ids), (states, ids + 1), (states.astype('f8'), ids)):
            np.savez(self.cache, H=array, labels=labels)
            self.rebind(self.cache)
            self.rejected(reason='Cached')

    def test_wrong_replay_positions_and_nonlocal_sidecar_paths(self):
        C.run(*self.args)
        original = self.trace.read_text()
        for index, key, bad in ((0, 'prompt_token_ids', [1, 4]), (0, 'replay_token_ids', [7]),
                                (0, 'data_file', '../other.bin'), (1, 'data_offset_bytes', 4),
                                (2, 'input_position', 4), (2, 'offset_bytes', 4), (-1, 'tensor_omissions', {'x': 1})):
            events = [json.loads(line) for line in original.splitlines()]
            events[index][key] = bad
            self.trace.write_text(''.join(json.dumps(e) + '\n' for e in events))
            self.rebind(self.trace)
            self.rejected(reason=key)

    def test_changed_logits_rebound_in_manifest(self):
        C.run(*self.args)
        z = np.fromfile(self.logits, dtype='<f4')
        for val, message in ((999., 'logits inconsistent'), (np.nan, 'Non-finite')):
            z[0] = val
            z.tofile(self.logits)
            self.rebind(self.logits)
            self.rejected(reason=message)
        self.logits.write_bytes(b'x')
        self.rebind(self.logits)
        self.rejected(reason='sidecar length')

    def test_stale_audit_and_late_mutations(self):
        C.run(*self.args)
        C.audit(*self.args)
        receipt = self.run / 'audit.json'
        original = receipt.read_bytes()
        replace_json(receipt, captures=1)
        self.rejected(C.analyze, 'Audit belongs')
        receipt.write_bytes(original)

        def change_during_fit(*args):
            self.log.write_bytes(b'updated')
            return {'verdict': {}}

        self.fit.side_effect = change_during_fit
        with self.assertRaisesRegex(ValueError, 'SHA/stat'):
            C.analyze(*self.args)
        self.assertFalse((self.run / 'analysis.json').exists())


ROOT = Path(os.environ.get('GGUF_DEBUG_DATA_ROOT', Path(__file__).resolve().parents[1]))
SOURCE = ROOT / 'traces/multiprompt-source/research-v150-source'


@unittest.skipUnless((SOURCE / 'trunc-CPU-ON.jsonl').is_file(), 'Optional V150 evidence unavailable')
class ExistingEvidence(unittest.TestCase):
    def test_registered_protocol_full_schedule_and_original_counterexample(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'), \
                patch.object(C.subprocess, 'run') as native, patch.object(C.A, 'run_analysis') as fit:
            p = Path(tmp) / 'candidate.json'
            C.protocol(p, repo, ROOT)
            self.assertEqual(p.read_bytes(), (repo / C.REGISTERED).read_bytes())
            session = Path(tmp) / 'freeze-only'
            C.freeze(session, p, repo, ROOT)
            self.assertEqual(V.read(session / 'freeze.json')['expected_captures'], 160)
            self.assertEqual(V.read(p)['capture']['frames'], 2168)
            self.assertEqual(V.read(p)['capture']['expected_files'], 800)
            # A completed status and bogus provenance must never reach the head or solver.
            replace_json(session / 'freeze.json', protocol_sha256='invalid')
            V.write_new(session / 'attempt.json', {'protocol_sha256': 'invalid'})
            V.write_new(session / 'results.json', {'status': 'completed', 'native_attempted': 0,
                                                  'native_completed': 0, 'outputs': {'missing.jsonl': {}}})
            V.write_new(session / 'audit.json', {'status': 'verified_native_captures'})
            with self.assertRaisesRegex(ValueError, 'protocol_sha256'):
                C.analyze(session, repo, ROOT)
            self.assertFalse((session / 'analysis.json').exists())
            native.assert_not_called()
            fit.assert_not_called()

    def test_independent_reader_with_native_v150_traces_and_real_gguf(self):
        model = ROOT / C.P.BASE_MODEL_REL
        self.assertEqual(V.sha(model), C.P.BASE_MODEL_SHA)
        head = C.A.Head(model)
        for name, count in (('trunc', 29), ('ceil', 7)):
            trace = SOURCE / (name + '-CPU-ON.jsonl')
            run, ref = C.frame_states(trace)
            _, states, labels, error = V.raw_states(trace, model, run['prompt_token_ids'],
                                                    run['replay_token_ids'] + [C.P.EOS], head)
            self.assertEqual(len(labels), count)
            self.assertEqual(states.tobytes(), ref.tobytes())
            self.assertLess(error, V.MAX_LOGIT_ERROR)


if __name__ == '__main__':
    unittest.main()
