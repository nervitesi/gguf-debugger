from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiments.decode_calibration_study import run


class DecodeCalibrationStudyTests(unittest.TestCase):
    def test_completed_capture_attempt_is_never_implicitly_restarted(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'attempt.json').write_text('{}')
            with patch('experiments.decode_calibration_study.read',return_value={}),patch('experiments.decode_calibration_study.verify'):
                with self.assertRaisesRegex(ValueError,'restart'):run(directory)
