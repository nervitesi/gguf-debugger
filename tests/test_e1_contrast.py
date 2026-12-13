"""Check the score orientation separately from matching an entire answer."""
import unittest

from research.e1 import contrast


class TestTieMargin(unittest.TestCase):
    def test_order_does_not_imply_correct_signs(self):
        r = contrast.gap_stats([(4., 3.), (-1., -2.), (1., -1.), (0., 0.)])
        self.assertEqual((r['correct_order'], r['opposite_and_correct']), (3, 1))
        self.assertEqual((r['always_le'], r['always_lt']), (1, 1))

    def test_both_real_generations_reach_same_operator(self):
        observed = contrast.portable()
        x, y = [observed['native'][k] for k in contrast.PAIR]
        self.assertEqual([x['step_1based'], y['step_1based']], [8, 8])
        self.assertTrue(x['base_le_minus_lt'] < 0 < x['edited_le_minus_lt'])
        self.assertTrue(y['base_le_minus_lt'] < 0 < y['edited_le_minus_lt'])
        self.assertTrue(not x['base_pass'] and x['edited_pass'])
        self.assertTrue(y['base_pass'] and not y['edited_pass'])
        self.assertEqual(observed['forced_fork']['edit_T']['always_le'], 16)
