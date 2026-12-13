"""Checks for the read-only, first-divergence analysis."""

import hashlib
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from research.fresh24.inspect_logits import checked_bytes, compare


@unittest.skipIf(np is None, 'Raw logit checks require NumPy')
class Fresh24LogitsTests(unittest.TestCase):
    @staticmethod
    def trace(ids, scores):
        return ids, [{'piece': str(i)} for i in ids], np.array(scores, dtype='<f4')

    def test_compare_includes_decisive_frame_but_stops_before_different_inputs(self):
        old = self.trace([0, 0, 1], [[4, 3], [4, 3], [1, 2]])
        new = self.trace([0, 1, 0], [[4, 2], [4, 5], [6, 4]])
        count, change = compare('test', ('a', 'CPU'), ('b', 'CPU'), old, new, [1])
        self.assertEqual(count, 2)
        self.assertEqual(change['step_1based'], 2)
        self.assertEqual(change['token_ids_left_right'], [0, 1])
        self.assertEqual(change['edited_winners'], [False, True])
        self.assertEqual(change['margin_left_minus_right'], [1.0, -1.0])
        # Mutate a coordinate outside the edit, at the decisive step.
        new[2][1, 0] = 3.5
        with self.assertRaisesRegex(ValueError, 'unedited'):
            compare('test', ('a', 'CPU'), ('b', 'CPU'), old, new, [1])

    def test_bit_equality_sees_signed_zero_even_when_ids_are_identical(self):
        old = self.trace([1], [[0., 1.]])
        new = self.trace([1], [[-0., 1.]])
        with self.assertRaisesRegex(ValueError, 'unedited'):
            compare('test', ('a', 'CPU'), ('b', 'CPU'), old, new, [1])
        self.assertEqual(compare('test', ('a', 'CPU'), ('a', 'Metal'), old, new), (1, None))

    def test_incomplete_stream_is_not_a_match(self):
        old = self.trace([1], [[0., 1.]])
        new = self.trace([1, 1], [[0., 1.], [0., 1.]])
        with self.assertRaisesRegex(ValueError, 'unmatched stop'):
            compare('test', (), (), old, new)

    def test_reject_same_length_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = directory / 'data'
            receipt = {'data': hashlib.sha256(b'abc').hexdigest()}
            data.write_bytes(b'abc')
            self.assertEqual(checked_bytes(directory, 'data', receipt), b'abc')
            data.write_bytes(b'abc'[::-1])
            with self.assertRaisesRegex(ValueError, 'data'):
                checked_bytes(directory, 'data', receipt)
