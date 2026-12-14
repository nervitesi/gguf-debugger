import unittest
from research.e3b.design import pilot,cases
class Design(unittest.TestCase):
 def test_sizes_and_partitions(self):
  self.assertEqual(len(pilot()),48)
  for k in ('add','negate','copy','last'):
   sets=[{(v['a'],v['b']) for v in cases(k,s)} for s in ('fit','dev','test')]
   self.assertTrue(all(sets));self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
 def test_oracles(self):
  for r in pilot():
   expected=str(r['a']+r['b']) if r['kind']=='add' else str(-r['a']) if r['kind']=='negate' else str(r['a']) if r['kind']=='copy' else str(r['b'])
   self.assertEqual(r['answer'],expected)
