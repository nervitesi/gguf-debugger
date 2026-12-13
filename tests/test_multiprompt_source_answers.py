import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import multiprompt_source_answers as study


class FullSourceStorageGateTests(unittest.TestCase):
    def test_full65_budget_includes_all64steps_and_reserve(self):
        self.assertEqual(study.RESERVE, 3669065728)
        self.assertGreater(study.RESERVE, 65 * 64 * 151936 * 4 + 1024**3)

    def test_insufficient_disk_never_calls_native_runner_or_creates_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'protocol.json').write_text(json.dumps({'reserve_bytes': study.RESERVE}))
            with patch.object(study, 'verify'), patch.object(study.shutil, 'disk_usage', return_value=type('Usage', (), {'free': study.RESERVE - 1})()), patch.object(study.original_runner, 'run') as native:
                state = study.preflight(d)
                self.assertEqual(state['shortfall_bytes'], 1)
                with self.assertRaisesRegex(ValueError, 'BEFORE'):
                    study.run(d)
                native.assert_not_called()
            self.assertFalse((d / 'attempt.json').exists())

    def test_storage_can_be_rechecked_after_change_without_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'protocol.json').write_text(json.dumps({'reserve_bytes': study.RESERVE}))
            with patch.object(study, 'verify'), patch.object(study.shutil, 'disk_usage', return_value=type('Usage', (), {'free': study.RESERVE})()), patch.object(study.original_runner, 'run') as native:
                study.run(d)
                native.assert_called_once_with(d.resolve())
            (d / 'attempt.json').write_text('preserve attempt')
            with patch.object(study.original_runner, 'run') as native:
                with self.assertRaisesRegex(ValueError, 'retry'):
                    study.run(d)
                native.assert_not_called()
            self.assertEqual((d / 'attempt.json').read_text(), 'preserve attempt')


if __name__ == '__main__':
    unittest.main()
