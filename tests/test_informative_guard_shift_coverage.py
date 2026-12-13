import unittest
from experiments.audit_informative_guard_shift_coverage import evaluate


class BoundedShiftCoverageTests(unittest.TestCase):
    def task(self,code,examples):return evaluate(code,{'name':'rotate','arguments':['v','k'],'examples':[{'arguments':[v,k],'expected':e} for v,k,e in examples]})

    def test_reference_rotation_against_byte_string_oracle(self):
        examples=[]
        for v in (0,1,128,129,254,255):
            for k in (0,1,7,8,9,17,24):
                bits=f'{v:08b}';n=k%8;rotated=bits[-n:]+bits[:-n] if n else bits;examples.append((v,k,int(rotated,2)))
        r=self.task('def rotate(v,k):\n return ((v >> (k % 8)) | (v << (8 - k % 8))) & 255',examples)
        self.assertEqual(r['status'],'pass');self.assertEqual(len(r['examples']),42)

    def test_real_wrong_rotate_expression_is_not_mislabeled_correct(self):
        r=self.task('def rotate(v,k):\n return (v << k) & 255',[(129,1,192),(129,0,129),(129,8,129)])
        self.assertEqual([v['passed'] for v in r['examples']],[False,True,False])
        self.assertEqual(r['status'],'logic_failure')

    def test_unsafe_or_expensive_syntax_and_noninteger_values_remain_uncovered(self):
        for body in ('__import__("os").system("false")','v << 100000000','v << -1','True','v ** k','(1 << 128) * (1 << 128)'):
            with self.subTest(body=body):self.assertEqual(self.task('def rotate(v,k):\n return '+body,[(1,1,1)])['status'],'uncovered')
