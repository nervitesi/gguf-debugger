import copy,unittest
from collections import Counter
from experiments.response_family_fresh24 import fresh_tasks,oracle
from experiments.circuit_fresh20 import check_authored_reference

class ResponseFamilyFresh24Tests(unittest.TestCase):
    def test_all_authored_references_pass_independent_primary_and_large_integer_oracles(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),16)
        for t in tasks:check_authored_reference(t)
        self.assertEqual(sum(len(t['examples']) for t in tasks),128);self.assertEqual(sum(len(t['stress_examples']) for t in tasks),32)
    def test_exact_strata_and_no_supplied_expression_in_full_return(self):
        tasks=fresh_tasks();self.assertEqual(Counter(t['condition'] for t in tasks),{'full_return':12,'conditioned_stop':2,'conditioned_continue':2})
        self.assertEqual(len(set(t['name'] for t in tasks)),16)
        for t in tasks:
            self.assertEqual(t['evaluation_prefix'],t['prefix']+t['partial_expression'])
            self.assertTrue(t['reference'].startswith(t['partial_expression']))
            self.assertEqual(t['role'],'fresh24_permanently_NEVERFIT')
    def test_truncation_differs_from_floor_and_given_continue_requires_suffix(self):
        self.assertEqual(oracle('trunc',[-29,8]),-3);self.assertEqual(oracle('floor',[-29,8]),-4)
        for t in fresh_tasks():
            if t['condition']=='conditioned_continue':
                broken=copy.deepcopy(t);broken['reference']=t['partial_expression']
                with self.assertRaises(ValueError):check_authored_reference(broken)
