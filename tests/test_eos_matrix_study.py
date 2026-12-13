import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.eos_matrix_study import disjoint,run


class EOSMatrixStudyTests(unittest.TestCase):
    def test_fresh_names_and_prompts_both_must_be_disjoint(self):
        task={'name':'new','prompt':'new prompt'};disjoint([task],[{'name':'old','prompt':'old prompt'}])
        for seen in [[{'name':'new','prompt':'other'}],[{'name':'other','prompt':'new prompt'}]]:
            with self.assertRaises(ValueError):disjoint([task],seen)
        with self.assertRaises(ValueError):disjoint([task,task],[])

    def test_attempt_blocks_an_implicit_second_fit(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'attempt.json').write_text('{}')
            with patch('experiments.eos_matrix_study.read',return_value={}),patch('experiments.eos_matrix_study.verify'):
                with self.assertRaisesRegex(ValueError,'restart'):run(d)
