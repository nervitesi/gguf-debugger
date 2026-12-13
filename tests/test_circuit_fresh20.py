import unittest
from experiments.circuit_fresh20 import fresh_tasks,oracle,check_authored_reference
from experiments.audit_full_response import semantic
from gguf_debugger.python_cases import evaluate_python_cases


class Fresh20Tests(unittest.TestCase):
    def test_independent_primary_and_stress_oracles(self):
        tasks=fresh_tasks();self.assertEqual(len(tasks),12)
        self.assertEqual(sum(len(t['examples'])+len(t['stress_examples']) for t in tasks),120)
        for t in tasks:
            with self.subTest(task=t['name']):
                self.assertEqual(check_authored_reference(t)['status'],'pass')

    def test_ties_exact_integers_and_selected_types(self):
        self.assertEqual(oracle('endpoint',[0,-9,9]),9)
        self.assertFalse(oracle('side',[0,1,0]));self.assertFalse(oracle('xor',[0,2,3]))
        self.assertIs(oracle('middle',[[False,True],0]),True)
        big=2**137+219;self.assertEqual(oracle('half',[big,2]),(big+3)//2)
        self.assertEqual(oracle('bits',[big,0]),big)
        with self.assertRaises(ValueError):oracle('unknown',[])
