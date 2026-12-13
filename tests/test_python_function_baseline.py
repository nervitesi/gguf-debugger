import unittest

from experiments.python_function_baseline import evaluate_function,CASES
from experiments.native_output_study import PREFIXES


class PythonFunctionBaselineTests(unittest.TestCase):
    def test_declared_pure_functions_and_next_top_level_boundary(self):
        completions={'add':' a + b\n\nprint("not part of the function")',
                     'even':' n % 2 == 0','reverse':' text[::-1]'}
        for name,suffix in completions.items():
            r=evaluate_function(PREFIXES[name],suffix,CASES[name])
            self.assertTrue(r['passed'],r);self.assertEqual(r['examples_passed'],3)
            self.assertNotIn('print',r['extracted_code'])

    def test_wrong_logic_type_and_unsupported_calls_are_rejected(self):
        for name,suffix in [('add',' a - b'),('even',' 1'),('reverse',' text'),('add',' __import__("os").getcwd()')]:
            self.assertFalse(evaluate_function(PREFIXES[name],suffix,CASES[name])['passed'])

    def test_value_and_ast_budgets_are_bounded(self):
        r=evaluate_function(PREFIXES['reverse'],' text * 1000000',CASES['reverse'])
        self.assertFalse(r['passed']);self.assertIn('bound',r['error'])
        r=evaluate_function(PREFIXES['add'],' '+'+'.join(['a']*100),CASES['add'])
        self.assertFalse(r['passed']);self.assertIn('bounded',r['error'])
