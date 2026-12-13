import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_llama
from gguf_debugger.output_inverse import _snapshot
from gguf_debugger.output_response import plan_response_weights, export_response_weights
from gguf_debugger.provenance import source_stat


class OutputResponseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.model = write_tiny_llama(self.root/'source.gguf')
        self.edit = self.trace('edit', [[1,0,0]+[0]*29, [0,1,0]+[0]*29], [59])
        self.preserve = self.trace('preserve', [[0,0,1]+[0]*29], [])

    def trace(self, name, activations, replay):
        path = self.root/(name+'.jsonl')
        run = {'event': 'run', 'run_id': name, 'n_predict': 0, 'interactive': False,
               'prompt_token_ids': [4], 'prompt_token_count': 1, 'replay_token_ids': replay,
               'tensor_data_byte_order': 'little', 'tokenizer': {'vocab_size': 260},
               'source_files': [{'path': str(self.model), 'stat': source_stat(self.model),
                                 'size_bytes': self.model.stat().st_size}],
               'logits_file': path.name+'.logits.bin', 'adapter_files': [],
               'eos_token_id': 2, 'eot_token_id': -1}
        events = [run]
        for i, activation in enumerate(activations):
            phase = 'prefill' if i == 0 else 'decode'
            events += [{'event': 'tensor', 'run_id': name, 'name': 'result_norm', 'phase': phase,
                        'token_position_end_exclusive': i+1, 'dtype': 'f32', 'shape': [32,1,1,1],
                        'capture_partial': False, 'captured_bytes': 128,
                        'capture_layout': 'ggml_logical_axis_0_fastest', 'data_offset_bytes': i*128,
                        'data_file': path.name+'.data.bin'},
                       {'event': 'logits', 'phase': phase, 'input_token_id': 4 if i == 0 else replay[i-1],
                        'input_position': i, 'offset_bytes': i*1040, 'vocab_size': 260}]
        events.append({'event': 'summary', 'status': 'completed'})
        path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        Path(str(path)+'.data.bin').write_bytes(b''.join(struct.pack('<32f', *a) for a in activations))
        Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f', 2, *([0]*259))*len(activations))
        return path

    def allowed(self, file):
        path = Path(file).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError('Outside configured roots')
        return path

    def plan(self, **kwargs):
        return plan_response_weights([self.edit], [self.preserve], self.root/'plan.json', self.allowed, **kwargs)

    def test_content_and_eos_do_not_steal_each_others_margin(self):
        result = self.plan()
        artifact = json.loads(Path(result['recording_file']).read_text())
        rows = {r['target_token_id']: r for r in artifact['rows']}
        self.assertEqual(set(rows), {2,59})
        self.assertEqual(rows[59]['new_row_f32'], [3]+[0]*31)
        self.assertEqual(rows[2]['new_row_f32'], [0,3]+[0]*30)
        self.assertEqual(artifact['traces'][0]['response_token_ids'], [59,2])
        for p in result['predictions'][:2]:
            self.assertEqual(p['predicted_target_margin'], 1)
        self.assertTrue(all(v == 0 for v in result['predictions'][2]['predicted_logit_deltas'].values()))
        self.assertNotIn('new_row_f32', result['rows'][0])
        exported = export_response_weights(result['recording_file'], self.root/'candidate.gguf', self.allowed)
        self.assertEqual(exported['changed_rows'], [2,59])
        self.assertTrue(exported['all_other_file_bytes_identical'])
        self.assertEqual(self.model.stat().st_size, Path(exported['file']).stat().st_size)

    def test_single_step_api_still_rejects_decode_and_frame_bounds_fail(self):
        with self.assertRaises(ValueError):
            _snapshot(self.edit, self.allowed)
        for index in (-1, 2, 16, True):
            with self.assertRaises(ValueError):
                _snapshot(self.edit, self.allowed, frame_index=index)

    def test_conflicting_steps_fail_without_a_plan(self):
        self.edit = self.trace('conflict', [[1]+[0]*31, [1]+[0]*31], [59])
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            self.plan()
        self.assertFalse((self.root/'plan.json').exists())

    def test_terminal_must_match_source_tokenizer(self):
        events = [json.loads(line) for line in self.edit.read_text().splitlines()]
        events[0]['eos_token_id'] = 3
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError, 'terminal token'):
            self.plan()

    def test_vocabulary_bound_is_checked_before_payload_reads(self):
        events = [json.loads(line) for line in self.edit.read_text().splitlines()]
        events[0]['tokenizer']['vocab_size'] = 262145
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in events))
        Path(str(self.edit)+'.logits.bin').unlink()
        with self.assertRaisesRegex(ValueError, 'vocabulary must be'):
            self.plan()

    def test_multiple_backend_trajectories_and_global_point_bound(self):
        second = self.trace('other-backend', [[1,0,0]+[0]*29, [0,1,0]+[0]*29], [59])
        result = plan_response_weights([self.edit, second], [self.preserve], self.root/'joint.json', self.allowed)
        self.assertEqual(len(result['predictions']), 5)
        with self.assertRaisesRegex(ValueError, 'sixteen'):
            plan_response_weights([self.edit]*9, [], self.root/'too-big.json', self.allowed)

    def test_repeated_token_steps_and_full_preservation_trajectory(self):
        self.edit = self.trace('repeated', [[1,0,0,0]+[0]*28, [0,1,0,0]+[0]*28,
                                            [0,0,1,0]+[0]*28], [59,59])
        self.preserve = self.trace('keep-trajectory', [[0,0,0,1]+[0]*28, [0,0,0,2]+[0]*28], [4])
        result = self.plan()
        self.assertEqual(result['traces'][0]['response_token_ids'], [59,59,2])
        self.assertEqual(len(result['predictions']),5)
        self.assertTrue(all(p['predicted_target_margin'] == 1 for p in result['predictions'][:3]))
        self.assertTrue(all(v == 0 for p in result['predictions'][3:] for v in p['predicted_logit_deltas'].values()))

    def test_early_terminal_and_excessive_row_norm_fail(self):
        bad = self.trace('early-terminal', [[1,0]+[0]*30,[0,1]+[0]*30], [2])
        with self.assertRaisesRegex(ValueError, 'only at the end'):
            plan_response_weights([bad], [], self.root/'early.json', self.allowed)
        with self.assertRaisesRegex(ValueError, 'norm exceeds'):
            self.plan(max_row_delta_l2=.1)

    def test_tampering_and_overwrite_are_rejected(self):
        result = self.plan()
        path = Path(result['recording_file'])
        original = path.read_text()
        body = json.loads(original)
        body['rows'][0]['new_row_f32'][0] = 17
        path.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError, 'recomputed'):
            export_response_weights(path, self.root/'bad.gguf', self.allowed)
        self.assertFalse((self.root/'bad.gguf').exists())
        path.write_text(original)
        with self.assertRaisesRegex(ValueError, 'source overwrite'):
            export_response_weights(path, self.model, self.allowed)
        target = self.root/'exists.gguf'; target.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):
            export_response_weights(path, target, self.allowed)
        self.assertEqual(target.read_bytes(), b'existing')

    def test_actual_mcp_response_plan_and_export(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params = StdioServerParameters(command=sys.executable,
                args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root)],
                env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    result = await session.call_tool('model_plan_output_response', {
                        'edit_trace_files':[str(self.edit)], 'preserve_trace_files':[str(self.preserve)]})
                    self.assertFalse(result.isError, result.content)
                    self.assertEqual(len(result.structuredContent['rows']),2)
                    exported = await session.call_tool('model_export_output_response', {
                        'recording_file':result.structuredContent['recording_file']})
                    self.assertFalse(exported.isError, exported.content)
                    self.assertEqual(exported.structuredContent['changed_rows'],[2,59])
        asyncio.run(run())
