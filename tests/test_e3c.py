import unittest
from research.e3c.design import cases
class Design(unittest.TestCase):
 def test_counts(self):
  self.assertEqual([len(cases(s)) for s in ('fit','dev','test')],[12,7,12])
  self.assertEqual(len({x['prompt'] for s in ('fit','dev','test') for x in cases(s)}),31)
 def test_answers(self):
  for s in ('fit','dev','test'):
   for v in cases(s):self.assertIn(v['answer'],'ABCDEFGHIJKLMNOPQRSTUVWXYZ');self.assertIn(' '+v['answer']+'.',v['prompt'])
