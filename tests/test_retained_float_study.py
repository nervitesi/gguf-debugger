"""Independent oracle boundaries for the evaluation-only v74 cohort."""
import unittest
from experiments.retained_float_study import FRESH,oracle,evaluation_examples
from gguf_debugger.python_cases import evaluate_python_cases


class RetainedFloatOracleTests(unittest.TestCase):
    def test_all_frozen_reference_expressions_match_independent_oracles(self):
        for name,args,_,reference,inputs in FRESH:
            with self.subTest(name=name):
                examples,stress=evaluation_examples(name,inputs)
                self.assertEqual(len(examples)+len(stress),len(inputs))
                prefix='def '+name+'('+', '.join(args)+'):\n    return'
                result=evaluate_python_cases(prefix,reference,name,args,examples)
                self.assertTrue(result['passed'],result)

    def test_strict_and_inclusive_zero_boundaries_are_distinct_booleans(self):
        for value in (-2**100,-1,0,1,2**100):
            for name,expected in [('not_above_zero',value<=0),('accept_zero_or_less',value<=0),('is_below_zero',value<0),('exceeds_zero',value>0)]:
                result=oracle(name,[value]);self.assertIs(type(result),bool);self.assertEqual(result,expected)

    def test_pair_boundaries_and_signed_ties(self):
        for a in (-9,-1,0,1,9):
            for b in (-9,-1,0,1,9):
                self.assertIs(oracle('lower_or_equal',[a,b]),a<=b)
                self.assertIs(oracle('strictly_lower',[a,b]),a<b)
                self.assertIs(oracle('same_absolute',[a,b]),abs(a)==abs(b))
                self.assertEqual(oracle('smaller_signed_left',[a,b]),a if abs(a)<=abs(b) else b)
        self.assertEqual(oracle('smaller_signed_left',[-9,9]),-9)
        self.assertEqual(oracle('smaller_signed_left',[9,-9]),9)

    def test_sign_and_clamp_keep_int_type_at_zero_and_large_values(self):
        for value,sign,clamp in [(-2**100,-1,-1),(-1,-1,-1),(0,0,0),(1,1,1),(2**100,1,1)]:
            for name,expected in [('sign_indicator',sign),('clamp_to_unit',clamp)]:
                result=oracle(name,[value]);self.assertIs(type(result),int);self.assertEqual(result,expected)

    def test_unknown_oracle_is_not_silently_classified(self):
        with self.assertRaises(ValueError):oracle('unknown',[0])

    def test_large_inputs_are_retained_in_stress_pool_without_relaxing_primary(self):
        primary,stress=evaluation_examples('not_above_zero',[[-2**60],[0],[2**48],[2**48+1]])
        self.assertEqual([v['arguments'][0] for v in primary],[0,2**48])
        self.assertEqual([v['arguments'][0] for v in stress],[-2**60,2**48+1])
        self.assertEqual([v['expected'] for v in stress],[True,False])
