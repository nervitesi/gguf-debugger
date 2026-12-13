import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments import response_trajectory_study as study

class ResponseTrajectoryStudyTests(unittest.TestCase):
    def test_full_termination_is_required_and_overlong_answers_are_never_truncated(self):
        self.assertEqual(study.complete_targets([3,4],9,append_eos=True),[3,4,9])
        self.assertEqual(study.complete_targets([3,9],9,append_eos=False),[3,9])
        for ids,append in (([3],False),([9,3,9],False),([9],True),([3]*16,True)):
            with self.assertRaises(ValueError):study.complete_targets(ids,9,append_eos=append)
        self.assertEqual(len(study.complete_targets([3]*15,9,append_eos=True)),16)

    def test_first_mismatch_frame_is_real_but_subsequent_teacher_prefix_is_counterfactual(self):
        self.assertEqual(study.shared_prefix_frames([1,2,3,9],[1,5,6,9]),2)
        self.assertEqual(study.shared_prefix_frames([1,2,9],[1,2,9]),3)
        self.assertEqual(study.shared_prefix_frames([1,9],[2,9]),1)
        # EOS is scored, never silently dropped as a non-visible piece.
        m=study.step_metrics(np.array([2.,1.,3.]),2)
        self.assertTrue(m['desired_is_argmax']);self.assertEqual(m['desired_minus_best_other'],1.)
        tied=study.step_metrics(np.array([3.,3.,1.]),1)
        self.assertEqual(tied['desired_rank_strict'],1);self.assertFalse(tied['desired_is_argmax'])
        with self.assertRaises(ValueError):study.step_metrics(np.array([1.,np.nan]),0)

    def test_existing_run_is_refused_before_any_native_or_MCP_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp);(d/'protocol.json').write_text('{}');(d/'results.json').write_text('{}')
            with mock.patch.object(study,'verify'),mock.patch.object(study,'native') as native,mock.patch.object(study,'stdio_client') as mcp:
                with self.assertRaisesRegex(ValueError,'restarting'):asyncio.run(study.run(d))
            native.assert_not_called();mcp.assert_not_called()

    def test_both_full_reference_programs_are_independently_correct_on_all_signed_cases(self):
        from experiments.truncation_development_pool import tasks
        from experiments.audit_desired_edit import semantic
        from gguf_debugger.python_cases import evaluate_python_cases
        total=0
        for task in tasks():
            if task['name'] not in study.TASK_NAMES:continue
            rec={'evaluation':evaluate_python_cases(task['prefix'],task['reference'],task['name'],task['arguments'],task['examples'])}
            for stress in (False,True):
                result=semantic(rec,task,stress);self.assertEqual(result['status'],'pass');total+=len(result['examples'])
        self.assertEqual(total,20)
