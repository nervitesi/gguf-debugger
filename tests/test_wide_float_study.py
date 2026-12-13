import math
import unittest
from experiments.wide_float_study import FRESH,ARITHMETIC,oracle,stress_inputs
from experiments.audit_python_development import cpython
from gguf_debugger.python_cases import evaluate_python_cases


class WideFloatOracleTests(unittest.TestCase):
    def test_all60_primary_reference_cases_match_independent_oracles(self):
        count=0
        for name,args,_,reference,inputs in FRESH:
            prefix='def '+name+'('+', '.join(args)+'):\n    return'
            examples=[{'arguments':v,'expected':oracle(name,v)} for v in inputs]
            result=evaluate_python_cases(prefix,reference,name,args,examples)
            self.assertTrue(result['passed'],result);count+=len(inputs)
        self.assertEqual(count,60)

    def test_all20_large_integer_reference_cases_checked_separately(self):
        count=0
        for name,args,_,reference,_ in FRESH:
            examples=[{'arguments':v,'expected':oracle(name,v)} for v in stress_inputs(name)]
            if not examples:continue
            code='def '+name+'('+', '.join(args)+'):\n    return'+reference
            result=cpython({'evaluation':{'status':'unsupported','extracted_code':code}},{'name':name,'arguments':args,'examples':examples})
            self.assertEqual(result['status'],'pass');count+=len(result['examples'])
        self.assertEqual(count,20);self.assertEqual(len(ARITHMETIC),5)

    def test_signed_rounding_and_zero_sentinels_have_independent_exact_values(self):
        for a in (-2**60-1,-19,-1,0,1,19,2**60+1):
            for b in (-7,-3,-1,1,3,7):
                self.assertEqual(oracle('signed_floor_offset',[a,b,7]),a//b+7)
                self.assertEqual(oracle('remainder_divisor_sign',[a,b]),a%b)
                self.assertEqual(oracle('choose_nonzero_numerator',[a,b]),a//b if a else -11)
                self.assertEqual(oracle('exact_ratio_truncate',[a,b]),(abs(a)//abs(b))*(1 if (a<0)==(b<0) else -1))
        self.assertEqual(oracle('negative_marker',[0]),9);self.assertIs(oracle('below_or_equal_zero',[0]),True)

    def test_tie_sign_and_unknown_oracle_refusal(self):
        self.assertEqual(oracle('closest_magnitude',[-3,3]),-3)
        self.assertEqual(oracle('closest_magnitude',[3,-3]),3)
        self.assertEqual(oracle('bound_closed_interval',[0,2,2]),2)
        with self.assertRaises(ValueError):oracle('unknown',[0])
