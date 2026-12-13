import asyncio
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from fixture_gguf import write_tiny_llama
from gguf_debugger.output_inverse import dot, solve_direction, solve_equalities, plan_output_weights, export_output_weights
from gguf_debugger.provenance import source_stat


class OutputInverseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.model = write_tiny_llama(self.root/'source.gguf')
        self.edit = self.trace('edit', [1, 1, 1]+[0]*29)
        self.controls = [self.trace('keep0', [1]+[0]*31), self.trace('keep1', [0, 1]+[0]*30)]

    def trace(self, name, activation):
        path = self.root/(name+'.jsonl')
        run = {'event': 'run', 'run_id': name, 'n_predict': 0, 'interactive': False,
               'prompt_token_ids': [4], 'prompt_token_count': 1, 'replay_token_ids': [],
               'tensor_data_byte_order': 'little', 'tokenizer': {'vocab_size': 260},
               'source_files': [{'path': str(self.model), 'stat': source_stat(self.model),
                                 'size_bytes': self.model.stat().st_size}],
               'logits_file': path.name+'.logits.bin', 'adapter_files': []}
        tensor = {'event': 'tensor', 'run_id': name, 'name': 'result_norm', 'phase': 'prefill',
                  'token_position_end_exclusive': 1, 'dtype': 'f32', 'shape': [32,1,1,1],
                  'capture_partial': False, 'captured_bytes': 128,
                  'capture_layout': 'ggml_logical_axis_0_fastest', 'data_offset_bytes': 0,
                  'data_file': path.name+'.data.bin'}
        logits = {'event': 'logits', 'phase': 'prefill', 'input_token_id': 4,
                  'input_position': 0, 'offset_bytes': 0, 'vocab_size': 260}
        path.write_text(''.join(json.dumps(x)+'\n' for x in
                               [run, tensor, logits, {'event': 'summary', 'status': 'completed'}]))
        Path(str(path)+'.data.bin').write_bytes(struct.pack('<32f', *activation))
        Path(str(path)+'.logits.bin').write_bytes(struct.pack('<260f', 2, *([0]*259)))
        return path

    def allowed(self, file):
        path = Path(file).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError('Outside configured roots')
        return path

    def plan(self, **kwargs):
        return plan_output_weights(self.edit, 1, self.controls, self.root/'plan.json', self.allowed, **kwargs)

    def test_opt_in_joint_capacity_preserves_default_and_rejects_conflicts(self):
        vectors=[[float(i==j) for j in range(36)] for i in range(36)]
        with self.assertRaisesRegex(ValueError,'1..16'):
            solve_equalities(vectors,[1.]*36)
        delta,geometry=solve_equalities(vectors,[float(i) for i in range(36)],max_constraints=64)
        self.assertEqual(delta,[float(i) for i in range(36)])
        self.assertEqual(geometry['joint_rank'],36)
        with self.assertRaisesRegex(ValueError,'Incompatible'):
            solve_equalities(vectors+[vectors[-1]],[float(i) for i in range(36)]+[0.],max_constraints=64)
        for limit in (0,97,True,1.5):
            with self.assertRaises(ValueError):solve_equalities([[1]],[1],max_constraints=limit)

    def test_real_file_plan_preserves_controls_and_records_coefficients(self):
        result = self.plan()
        plan = json.loads(Path(result['recording_file']).read_text())
        self.assertEqual(plan['new_row_f32'], [0, 0, 3]+[0]*29)
        self.assertEqual(plan['predicted_target_margin'], 1)
        self.assertEqual([c['predicted_target_logit_delta'] for c in plan['constraints']], [3, 0, 0])
        self.assertFalse(plan['requires_untied_output_materialization'])
        self.assertFalse(plan['training_applied'])
        self.assertFalse(plan['weights_applied'])
        self.assertNotIn('new_row_f32', result)
        # An export plan never mutates the source and cannot replace an existing plan.
        self.assertEqual(source_stat(self.model), plan['source_stat'])
        with self.assertRaises(FileExistsError):
            self.plan()

    def test_projection_handles_dependent_constraints(self):
        delta, geometry = solve_direction([2, 3, 4], [[1,0,0], [2,0,0], [0,1,0]], 8)
        self.assertEqual(delta, [0, 0, 2])
        self.assertEqual(geometry['protected_rank'], 2)

    def test_joint_equalities_and_conflicts(self):
        delta, geometry = solve_equalities([[1,0,0], [1,1,0], [1,1,1]], [0,2,5])
        self.assertEqual(delta, [0,2,3])
        self.assertEqual(geometry['joint_rank'], 3)
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            solve_equalities([[1,0], [1,0]], [1,2])

    def test_joint_plan_export_and_role_reconstruction(self):
        extra = self.trace('extra', [1,1,2]+[0]*29)
        result = plan_output_weights(self.edit, 1, [self.controls[0]], self.root/'joint.json', self.allowed,
                                     additional_edit_trace_files=[extra])
        artifact = json.loads(Path(result['recording_file']).read_text())
        self.assertEqual([c['role'] for c in artifact['constraints']], ['edit','edit','preserve'])
        for target in result['joint_targets']:
            self.assertAlmostEqual(target['predicted_target_margin'], 1.)
        exported = export_output_weights(result['recording_file'], self.root/'joint.gguf', self.allowed)
        self.assertTrue(exported['all_other_file_bytes_identical'])

    def test_export_and_tampered_plan_rejection(self):
        result = self.plan()
        target = self.root/'export.gguf'
        exported = export_output_weights(result['recording_file'], target, self.allowed)
        self.assertTrue(exported['all_other_file_bytes_identical'])
        self.assertGreater(exported['changed_bytes'], 0)
        self.assertEqual(target.stat().st_size, self.model.stat().st_size)
        with self.assertRaises(FileExistsError):
            export_output_weights(result['recording_file'], target, self.allowed)
        plan = json.loads(Path(result['recording_file']).read_text())
        plan['new_row_f32'][0] = 123.
        Path(result['recording_file']).write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'recomputed'):
            export_output_weights(result['recording_file'], self.root/'tampered.gguf', self.allowed)
        self.assertFalse((self.root/'tampered.gguf').exists())

    def test_conflict_and_near_conflict_are_rejected(self):
        for a in ([1, 0], [1, 1e-9]):
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                solve_direction(a, [[1, 0]], 1)
        with self.assertRaisesRegex(ValueError, 'norm exceeds'):
            self.plan(max_delta_l2=.01)
        self.assertFalse((self.root/'plan.json').exists())

    def test_nonfinite_dimensions_and_bounds(self):
        for a, c, b in [([math.nan], [], 1), ([1], [[1,2]], 1), ([1], [], -1),
                        ([1], [[0]]*16, 1), ([0], [], 1)]:
            with self.assertRaises(ValueError):
                solve_direction(a, c, b)
        for kwargs in ({'margin': 0}, {'margin': 21}, {'max_delta_l2': math.inf}):
            with self.assertRaises(ValueError):
                self.plan(**kwargs)

    def test_changed_source_is_rejected(self):
        with self.model.open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'Source changed'):
            self.plan()

    def test_incomplete_activation_or_logits_fail(self):
        for suffix in ('.data.bin', '.logits.bin'):
            path = Path(str(self.edit)+suffix)
            original = path.read_bytes()
            path.write_bytes(original[:-1])
            with self.assertRaises(ValueError):
                self.plan()
            path.write_bytes(original)

    def test_edited_adapted_and_ambiguous_traces_fail(self):
        original = self.edit.read_text()
        events = [json.loads(line) for line in original.splitlines()]
        variants = []
        adapted = json.loads(json.dumps(events)); adapted[0]['adapter_files'] = [{'path': 'unused'}]; variants.append(adapted)
        variants.append([*events[:-1], {'event': 'debug_edit'}, events[-1]])
        variants.append([*events[:-1], events[1], events[-1]])
        for changed in variants:
            self.edit.write_text(''.join(json.dumps(e)+'\n' for e in changed))
            with self.assertRaises(ValueError):
                self.plan()
        self.edit.write_text(original)

    def test_outside_roots_is_rejected_before_shared_readers(self):
        original = self.edit.read_text()
        events = [json.loads(line) for line in original.splitlines()]
        events[0]['source_files'][0]['path'] = str(self.root.parent)
        self.edit.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError, 'Outside'):
            self.plan()

    def test_actual_mcp_returns_bounded_plan(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params = StdioServerParameters(command=sys.executable,
                args=['-m', 'gguf_debugger', 'mcp', '--root', str(self.root), '--work', str(self.root)],
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tool = next(t for t in (await session.list_tools()).tools if t.name == 'model_plan_output_weights')
                    self.assertFalse(tool.annotations.readOnlyHint)
                    result = await session.call_tool(tool.name, {'trace_file': str(self.edit), 'target_token_id': 1,
                        'preserve_trace_files': [str(p) for p in self.controls]})
                    self.assertFalse(result.isError, result.content)
                    self.assertEqual(result.structuredContent['predicted_target_margin'], 1)
                    self.assertEqual(result.structuredContent['coefficient_count'], 32)
                    self.assertFalse(result.structuredContent['native_effect_verified'])
                    exported = await session.call_tool('model_export_output_weights', {
                        'recording_file': result.structuredContent['recording_file']})
                    self.assertFalse(exported.isError, exported.content)
                    self.assertTrue(exported.structuredContent['all_other_file_bytes_identical'])
        asyncio.run(run())
