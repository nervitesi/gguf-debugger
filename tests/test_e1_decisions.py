"""Synthetic tests for the E1 post-hoc shift decomposition."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from research.e1 import decisions as d


@unittest.skipUnless(np is not None, 'Requires NumPy')
class TestDecisions(unittest.TestCase):
    def setUp(self):
        # The duplicated active constraint must share credit. The protected
        # row forces a zero response along the second coordinate.
        self.t = dict(row_ids=np.array([7, 9]), active=np.array([True, False]),
                      labels=np.array([-1, 7, 7, 9]), H=np.array([[0., 1.], [1., 1.], [1., 1.], [0., 1.]]),
                      selected=np.array([[2., 1.], [1., 2.], [1., 2.], [3., 1.]]),
                      other=np.array([5., 3., 3., 0.]), delta=np.array([[3., 0.], [0., 0.]]))
        self.labels = [('a', 0, 7), ('b', 2, 7), ('c', 1, 9)]

    def solve(self):
        return d.decompose(self.t, 7, self.labels, 1, 1e-6, 1.)

    def test_singular_with_untouched_competitor(self):
        delta, basis, src, error = self.solve()
        self.assertLess(error, 1e-10)
        self.assertEqual([x['id'] for x in src], ['a', 'b'])
        out = d.contributions(np.array([-2., 3.]), delta, basis, src)
        np.testing.assert_allclose(out['signed_by_source'], [-3., -3.])
        self.assertAlmostEqual(out['shift'], -6.)
        self.assertAlmostEqual(out['signed_by_position']['later'], -3.)
        self.assertEqual(out['top_dimensions'][0], dict(index=0, effect=-6.))

    def test_rejects_mismatched_training_order_and_delta(self):
        self.labels.reverse()
        with self.assertRaisesRegex(ValueError, 'Training order'):
            self.solve()
        self.labels.reverse()
        self.t['delta'][1, 0] = 1.
        with self.assertRaisesRegex(ValueError, 'Delta or response'):
            self.solve()

    def test_rejects_missing_contribution(self):
        delta, basis, src, _ = self.solve()
        with self.assertRaisesRegex(ValueError, 'Contribution'):
            d.contributions(np.ones(2), delta, basis[:, :-1], src[:-1])

    def test_byte_pieces_can_end_inside_unicode(self):
        self.assertEqual(d.bytes_for_piece('Ġ(Ċĉ'), b' (\n\t')
        self.assertEqual(d.bytes_for_piece('ĠÃ'), b' \xc3')
        self.assertEqual(d.bytes_for_piece('Ã©').decode('utf8'), 'é')
