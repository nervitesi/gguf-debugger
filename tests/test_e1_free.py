"""Frozen free scoring, arm separation and receipt behavior."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.e1.score import grade, target

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from research.e1 import free as f


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'experiments/e1-minimal-pairs-variants.json'
        cls.variants = {v['id']: v for v in json.loads(path.read_bytes())['variants']}

    def test_all_864_expected_answers_and_each_partner(self):
        count = 0
        for v in self.variants.values():
            score = grade(v, v['reference'], True)
            self.assertTrue(score['all_pass_and_eog'])
            count += len(score['flags'])
            if v['pair_id']:
                self.assertIn('fail', grade(v, self.variants[v['pair_id']]['reference'], True)['flags'])
        self.assertEqual(count, 864)

    def test_strict_type_and_integer_stress(self):
        self.assertEqual(target('trunc', -1, 3), 0)
        self.assertEqual(target('floor', -1, 3), -1)
        self.assertEqual(target('ceil', 1, -3), 0)
        self.assertEqual(target('tie_first', -5, 5), -5)
        self.assertEqual(target('tie_second', -5, 5), 5)
        v = self.variants['D0P1-trunc']
        self.assertEqual(grade(v, ' False', True)['primary_pass'], 0)
        score = grade(v, ' int(num / den)', True)
        self.assertTrue(score['primary_and_eog'])
        self.assertEqual(score['stress_pass'], 0)

    def test_never_execute_generated_statements(self):
        v = self.variants['D0P1-floor']
        self.assertEqual(grade(v, ' print(num)', True)['status'], 'unsupported')
        self.assertEqual(grade(v, ' num ** 1000000000', True)['status'], 'unsupported')
        self.assertEqual(grade(v, ' num.', True)['status'], 'syntax')
        self.assertEqual(grade(v, ' 1 // 0', True)['primary_fail'], 6)
        self.assertTrue(grade(v, ' num // den\n\nraise RuntimeError()', True)['all_pass'])
        self.assertFalse(grade(v, v['reference'], False)['all_pass_and_eog'])

    def test_alternative_correct_answer_need_not_match_reference(self):
        v = self.variants['T0P1-tie_first']
        text = ' min(left, right, key=abs)'
        self.assertNotEqual(v['reference'], text)
        self.assertTrue(grade(v, text, True)['all_pass_and_eog'])


@unittest.skipIf(np is None, 'Requires NumPy')
class FreeStudy(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(f.cohort('base')), 80)
        self.assertEqual(len(f.cohort('in_context')), 80)
        self.assertEqual(sum(len(f.cohort(a)) for a in f.ARMS if a != 'in_context'), 320)
        for a in f.c.COUNTS:
            self.assertEqual(len(f.cohort(a)), 40)
            self.assertTrue(all(v['half'] != a[-1] for v in f.cohort(a)))

    def test_compare_on_identical_input_only(self):
        n = f.matched([1, 2, 3], [1, 0, 0, 2])
        self.assertEqual(n, 2)
        a = np.array([[0, 1, 0], [1, 0, 2], [0, 1, 2]], dtype='<f4')
        b = a.copy()
        b[1, 0] = 3
        b[2, 2] = 0
        self.assertEqual(f.common_logits(a, b, n, [0]), 0)
        self.assertEqual(f.common_logits(a, b, n, []), 1)
        b[1, 1] = -0.
        self.assertEqual(f.common_logits(a, b, n, [0]), 1)

    def test_incomplete_or_failed_admission_rejected(self):
        name = 'edit_TC_on_A'
        good = dict(arm=name, passed=True, primary_sha256=f.c.PRIMARY_SHA,
                    original_source_sha256=f.c.capture.P.BASE_MODEL_SHA,
                    protected_states=277, protected_contexts=73, training_states=488,
                    training_contexts=32, native_attempted=210, native_completed=210,
                    maximum_native_drift=.001, unedited_bit_exact=True, off_on_identical=True,
                    minimum_margin=1.)
        f.require_admission(name, good)
        for bad in (dict(passed=False), dict(native_completed=209), dict(protected_states=276),
                    dict(maximum_native_drift=.00101), dict(minimum_margin=.999),
                    dict(unedited_bit_exact=False)):
            with self.assertRaises(ValueError):
                f.require_admission(name, {**good, **bad})

    def test_existing_directory_blocks_retry_before_native_launch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(f, 'FREE', Path(tmp)):
            (Path(tmp) / 'base').mkdir()
            with patch.object(f.subprocess, 'run') as native:
                with self.assertRaisesRegex(ValueError, 'retry'):
                    f.run('base')
                native.assert_not_called()
