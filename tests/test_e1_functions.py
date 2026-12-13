"""Stand-alone checks on already recorded E1 integer expressions."""
import unittest

from research.e1 import check_functions as f


class TestFalsification(unittest.TestCase):
    def setUp(self):
        self.v = dict(rule='tie_second', prefix='def choose(x, y):\n    return',
                      function_name='choose', arguments=['x', 'y'],
                      reference=' x if abs(x) < abs(y) else y')

    def test_domain_and_exact_sign(self):
        self.assertEqual(len(set(f.domain())), 63)
        self.assertEqual(len(f.cases('tie_second')), 3969)
        self.assertEqual(len(f.cases('ceil')), 3906)
        for rule, expected in [('trunc', -2), ('ceil', -2), ('floor', -3)]:
            self.assertEqual(f.oracle(rule, 7, -3), expected)
        self.assertEqual(f.oracle('trunc', -2**127 - 1, 2), -2**126)
        self.assertEqual(f.oracle('tie_second', -2, 2), 2)
        self.assertEqual(f.oracle('tie_first', -2, 2), -2)

    def test_zero_counterexamples(self):
        for code in (' min(x,y) if abs(x)<abs(y) else y', ' abs(x)<abs(y) and x or y'):
            res = f.grid(self.v, code)
            self.assertGreater(res['failed'], 0)
            self.assertEqual(res['first_failure'], dict(a='0', b='-1', observed='-1', expected='0'))

    def test_unsupported_is_not_a_pass_and_bools_are_not_ints(self):
        self.assertEqual(f.grid(self.v, ' strange(x,y)')['unknown'], 3969)
        self.assertEqual(f.grid(self.v, ' False')['failed'], 3969)

    def test_ignored_lines_and_expression_identity_are_separate(self):
        text = self.v['reference'] + '\nextra text'
        self.assertEqual(f.evaluate(self.v, text)[0], 'same_ast')
        v = dict(self.v, examples=[dict(arguments=[0, -1], expected=0)], stress_examples=[], role='control')
        row = dict(id='x', completion=text, stop='eog', assessment=f.score.grade(v, text, True))
        data = f.evaluate_saved({'x': v}, [row])['totals']
        self.assertEqual((data['extended_ended'], data['extended_clean']), (1, 0))
        with self.assertRaises(ValueError):
            f.evaluate_saved({'x': v}, [row, row])
