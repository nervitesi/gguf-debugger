import inspect
import unittest
from unittest.mock import patch
from experiments import fork_activation_study as original
from experiments import audit_fork_activations as auditor
from experiments.fork_capture_continuation import tensor_capture_complete, transformed_source, capture_or_reuse


class ForkCaptureContinuationTests(unittest.TestCase):
    def test_global_selected_graph_flags_do_not_truncate_complete_tensor(self):
        events=[{'event':'run','capture_partial':True},{'event':'tensor','capture_partial':False},
                {'event':'summary','capture_partial':True}]
        self.assertTrue(tensor_capture_complete(events))

    def test_partial_missing_or_absent_tensor_is_rejected(self):
        for events in ([],[{'event':'run','capture_partial':True}],
                       [{'event':'tensor','capture_partial':True}], [{'event':'tensor'}]):
            with self.subTest(events=events):self.assertFalse(tensor_capture_complete(events))

    def test_only_declared_guard_and_destination_substitutions(self):
        for function,guard in [(original.execute,"assert all(not e.get('capture_partial', False) for e in ev)"),
                               (auditor.audit,"assert all(not e.get('capture_partial',False) for e in ev)")]:
            text=transformed_source(function)
            restored=text.replace('assert tensor_capture_complete(ev)',guard).replace(
                "directory/'continued-results.json'","directory/'results.json'").replace(
                "directory/'continued-audit.json'","directory/'audit.json'")
            self.assertEqual(restored,inspect.getsource(function))

    def test_later_native_commands_delegate_unchanged(self):
        args=('dir','parent-on-1','model','prompt','CPU',0,[10],True,['filter'])
        with patch.object(original,'native',return_value='later') as native:
            self.assertEqual(capture_or_reuse(*args),'later');native.assert_called_once_with(*args)

    def test_first_command_has_no_implicit_native_fallback(self):
        with patch.object(original,'native') as native, patch('experiments.fork_capture_continuation.read',side_effect=ValueError('missing context')):
            from pathlib import Path
            with self.assertRaises(ValueError):capture_or_reuse(Path('/absent'),'parent-on-0','m','p','CPU',0,[],True,[])
            native.assert_not_called()


if __name__=='__main__':unittest.main()
