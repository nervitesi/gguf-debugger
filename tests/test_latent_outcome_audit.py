import unittest
from experiments.audit_latent_outcomes import outcomes,compare


def case(pass_all=True,stop='eog'):
    examples=[{'passed':pass_all} for _ in range(6)]
    return {'flags':['pass' if pass_all else 'fail']*6,'independent':{'status':'pass' if pass_all else 'logic_failure','examples':examples},'stop_reason':stop}


class LatentOutcomeAuditTests(unittest.TestCase):
    def test_correct_function_with_cutoff_is_not_terminated_answer(self):
        self.assertEqual(outcomes(case(True,'token_limit')),{'functional':True,'functional_and_eog':False,'cutoff':True})
        self.assertEqual(compare(case(),case(True,'token_limit')),{'functional':'preserved_pass','functional_and_eog':'regression'})

    def test_corrected_terminated_function_is_both_gains(self):
        self.assertEqual(compare(case(False,'token_limit'),case()),{'functional':'gain','functional_and_eog':'gain'})

    def test_cached_flags_cannot_hide_independent_failure(self):
        c=case(False);c['flags']=['pass']*6
        with self.assertRaises(AssertionError):outcomes(c)


if __name__=='__main__':unittest.main()
