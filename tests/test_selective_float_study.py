import unittest
from experiments.selective_float_study import FRESH,ARITHMETIC,oracle
from experiments.audit_python_development import cpython
from gguf_debugger.python_cases import evaluate_python_cases


class SelectiveFloatOracleTests(unittest.TestCase):
    def test_all60_primary_reference_cases_match_independent_oracles(self):
        total=0
        for name,args,_,reference,inputs in FRESH:
            prefix='def '+name+'('+', '.join(args)+'):\n    return';examples=[{'arguments':v,'expected':oracle(name,v)} for v in inputs];r=evaluate_python_cases(prefix,reference,name,args,examples);self.assertTrue(r['passed'],r);total+=len(inputs)
        self.assertEqual(total,60)

    def test_exact_signed_rounding_including_beyond_float_precision(self):
        for n in (-2**60-1,-19,-18,-1,0,1,18,19,2**60+1):
            for d in (-7,-3,-1,1,3,7):
                self.assertEqual(oracle('floor_ratio_integral',[n,d]),n//d)
                self.assertEqual(oracle('ceiling_ratio_integral',[n,d]),-(-n//d))
                self.assertEqual(oracle('signed_ratio_to_zero',[n,d]),(abs(n)//abs(d))*(1 if (n<0)==(d<0) else -1))
                self.assertIs(type(oracle('signed_ratio_to_zero',[n,d])),int)

    def test_strict_gate_zero_is_not_semantically_the_positive_branch(self):
        for name,sentinel in [('gate_ceiling_positive',17),('positive_numerator_ceil',-7)]:
            for d in (-3,3):
                self.assertEqual(oracle(name,[0,d]),sentinel);self.assertEqual(oracle(name,[-5,d]),sentinel)
                self.assertEqual(oracle(name,[5,d]),-(-5//d))
        self.assertIs(oracle('strict_upper_gate',[0]),False);self.assertIs(oracle('zero_or_below_gate',[0]),True)

    def test_all20_large_integer_reference_cases_remain_in_independent_stress(self):
        total=0
        for name,args,_,reference,_ in FRESH:
            if name not in ARITHMETIC:continue
            examples=[{'arguments':v,'expected':oracle(name,v)} for v in [[2**60+1,3],[2**60+1,-3],[-2**60-1,3],[-2**60-1,-3]]];code='def '+name+'('+', '.join(args)+'):\n    return'+reference
            result=cpython({'evaluation':{'status':'unsupported','extracted_code':code}}, {'name':name,'arguments':args,'examples':examples});self.assertEqual(result['status'],'pass');total+=len(result['examples'])
        self.assertEqual(total,20)

    def test_unknown_oracle_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):oracle('unknown',[0])
