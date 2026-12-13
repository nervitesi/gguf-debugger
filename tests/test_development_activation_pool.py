import unittest
from experiments.development_activation_pool import tasks, oracle, choose, outcomes, stress_evaluation
from experiments.audit_python_development import cpython
from gguf_debugger.python_cases import evaluate_python_cases


class DevelopmentPoolTests(unittest.TestCase):
    def test_all80_typed_examples_independently(self):
        count=0
        for t in tasks():
            examples=t['examples']+t['stress_examples'];code=t['prefix']+t['reference']
            ev=evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])
            self.assertTrue(ev['passed']);audit=cpython({'evaluation':{'status':'unsupported','extracted_code':code}},{**t,'examples':examples})
            self.assertEqual(audit['status'],'pass');self.assertTrue(stress_evaluation(t,ev)['passed']);count+=len(audit['examples'])
        self.assertEqual(count,80)

    def test_strict_and_closed_zero_are_distinct(self):
        self.assertEqual(oracle('positive_ceil',[0,-3]),23)
        self.assertEqual(oracle('positive_ceil_minus',[0,-3]),-19)
        self.assertEqual(oracle('negative_floor',[0,-3]),41)
        self.assertEqual(oracle('flag',[0]),61)
        self.assertIs(oracle('nonpositive',[0]),True)
        self.assertIs(type(oracle('sign',[0])),int)
        with self.assertRaises(ValueError):oracle('unknown',[1])

    def test_negative_and_large_integer_rounding(self):
        for n in (-2**160-1,-31,0,31,2**160+1):
            for d in (-7,-1,1,7):
                self.assertEqual(oracle('ceil',[n,d]),-(-n//d))
                self.assertEqual(oracle('trunc',[n,d]),(abs(n)//abs(d))*(1 if (n<0)==(d<0) else -1))

    def test_selection_rejects_unhealthy_or_identified_then_orders_losses_novelty_name(self):
        def row(name,loss=0,norm=1,healthy=True,new=True):
            return dict(name=name,candidate_lost_source_examples_both_backends=loss,minimum_backend_unconstrained_norm=norm,source_all_examples_pass_both_backends=healthy,unidentified_both_backends=new)
        rows=[row('bad',100,100,False),row('fixed',99,99,new=False),row('wide',0,100),row('z',2,3),row('a',2,3),row('small',2,1)]
        r=choose(rows);self.assertEqual(r['ranked_names'],['a','z','small','wide']);self.assertEqual(r['selected_name'],'a')
        self.assertEqual(choose(rows[:2])['status'],'no_eligible_pair_refused')
        self.assertIsNone(choose([])['selected_name'])

    def test_invalid_is_failure_unsupported_stays_unknown(self):
        self.assertEqual(outcomes({'status':'invalid_python','examples_total':6}),[False]*6)
        self.assertEqual(outcomes({'status':'unsupported','examples_total':6}),[None]*6)
        self.assertEqual(outcomes({'status':'logic_failure','examples_total':2,'examples':[{'passed':True},{'passed':False}]}),[True,False])
        with self.assertRaises(AssertionError):outcomes({'status':'pass','examples_total':2,'examples':[]})


if __name__=='__main__':unittest.main()
