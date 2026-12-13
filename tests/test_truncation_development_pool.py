import unittest
from experiments.truncation_development_pool import tasks,oracle,choose,stress_evaluation,outcomes
from experiments.audit_python_development import cpython
from gguf_debugger.python_cases import evaluate_python_cases


class TruncationDevelopmentPoolTests(unittest.TestCase):
    def test_all80_reference_cases_and6_scaffolds(self):
        count=0;scaffolds=0
        for t in tasks():
            ev=evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples']);self.assertTrue(ev['passed']);self.assertTrue(stress_evaluation(t,ev)['passed'])
            all_examples=t['examples']+t['stress_examples'];r=cpython({'evaluation':{'status':'unsupported','extracted_code':t['prefix']+t['reference']}},{**t,'examples':all_examples});self.assertEqual(r['status'],'pass');count+=len(r['examples']);scaffolds+=bool(t['authored_scaffold'])
        self.assertEqual((count,scaffolds),(80,6))

    def test_oracles_signed_exact_and_bigints_independent_integer_formula(self):
        for n in (-2**160-1,-37,-1,0,1,37,2**160+1):
            for d in (-8,-1,1,8):
                self.assertEqual(oracle('trunc',[n,d]),(abs(n)//abs(d))*(1 if (n<0)==(d<0) else -1))
                self.assertIs(oracle('sign_bool',[n,d]),n*d>=0)
        self.assertIs(oracle('sign_bool',[1,0]),True)
        with self.assertRaises(ValueError):oracle('unknown',[1,1])

    def test_strict_risk_prefill_selection_and_no_zero_loss_fallback(self):
        def row(name,loss=2,novelty=1,healthy=True,diverges=True,new=True,metal=2):
            return dict(name=name,candidate_lost_source_examples_both_backends=loss+metal,candidate_lost_source_examples_per_backend={'CPU':loss,'Metal':metal},minimum_backend_unconstrained_norm=novelty,source_all_examples_pass_both_backends=healthy,prefill_first_token_differs_both_backends=diverges,unidentified_both_backends=new)
        rows=[row('unsafe',20,100,healthy=False),row('later',20,100,diverges=False),row('one_backend',20,100,metal=0),row('known',20,100,new=False),row('none',0,100,metal=0),row('z'),row('a'),row('loss_priority',3,.1)]
        r=choose(rows);self.assertEqual(r['ranked_names'],['loss_priority','a','z']);self.assertEqual(r['future_fit_backend'],'CPU')
        self.assertEqual(choose(rows[:5])['status'],'no_eligible_regressing_prefill_refused')
        self.assertIsNone(choose([])['selected_name'])

    def test_large_integer_stress_never_executes_string_or_list_repetition(self):
        t=tasks()[0]
        for body in ("'x' * n",'[n] * n','(n,d)[0]'):
            r=stress_evaluation(t,{'extracted_code':f"def {t['name']}(n,d):\n return "+body});self.assertEqual(r['status'],'unsupported');self.assertEqual(outcomes(r),[None]*4)

    def test_unsupported_primary_remains_unknown_for_independent_selection(self):
        from experiments.audit_truncation_development_pool import semantic
        t=tasks()[0];rec={'evaluation':{'status':'unsupported','extracted_code':t['prefix']+t['reference']}}
        flags,checked=semantic(rec,t,'examples');self.assertEqual(flags,[None]*6);self.assertEqual(checked['status'],'uncovered_by_independent_subset')
