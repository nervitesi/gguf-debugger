from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiments import decode_calibration_continuation as c


class DecodeCalibrationContinuationTests(unittest.TestCase):
    def test_path_coercion_keeps_unchanged_verifier_and_all_other_arguments(self):
        args=({'trace_file':'trace'},'source',{},object(),object(),object())
        with patch.object(c,'_trajectory',return_value='result') as verifier:
            self.assertEqual(c.source_trajectory(*args),'result')
        actual=verifier.call_args.args;self.assertEqual(actual[1],Path('source'))
        for i in (0,2,3,4,5):self.assertIs(actual[i],args[i])

    def test_first_capture_reuse_checks_original_command_and_never_executes_native(self):
        case={'task':{'prompt':'p'},'backend':'CPU','replay_token_ids':[7],'frames':2,'source_record':{'trace':'old'}}
        p={'source':'source','cases':[case],'filters':['f']};ev=[{'replay_token_ids':[7],'source_files':[{'path':'source'}]}]
        with patch.object(c,'read',side_effect=[p,{}]),patch.object(c,'check'),patch.object(c,'trace',side_effect=[(ev,[{},{}],b'rows'),([],[],b'rows')]),patch.object(c,'native',side_effect=AssertionError('must not rerun')):
            path,events=c.capture_or_reuse(Path('/tmp'),'source-on-0',Path('source'),'p','CPU',0,[7],True,['f'])
        self.assertEqual(path,Path('/tmp/source-on-0.jsonl'));self.assertIs(events,ev)
        with patch.object(c,'read',return_value=p),patch.object(c,'native',side_effect=AssertionError('must not rerun')):
            with self.assertRaises(AssertionError):c.capture_or_reuse(Path('/tmp'),'source-on-0',Path('different'),'p','CPU',0,[7],True,['f'])

    def test_only_missing_later_capture_invokes_original_native(self):
        args=(Path('/tmp'),'source-on-1',Path('source'),'p','Metal',0,[7],True,['f'])
        with patch.object(c,'native',return_value='record') as native:self.assertEqual(c.capture_or_reuse(*args),'record')
        native.assert_called_once_with(*args)

    def test_no_implicit_continuation_restart(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'continuation-attempt.json').write_text('{}')
            with patch.object(c,'read',return_value={}),patch.object(c,'verify'),patch.object(c,'check'):
                with self.assertRaisesRegex(ValueError,'restart'):c.resume(d)

    def test_resumed_numeric_body_is_exactly_original_with_declared_guard_reuse_changes(self):
        import inspect
        from experiments import decode_calibration_study as original
        self.assertEqual(inspect.getsource(c.resume).strip(),c.expected_resume_source(inspect.getsource(original.run)).strip())
