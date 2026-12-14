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
 def test_domains(self):
  from research.e3b.autonomous import predict
  for a,b in [(True,1),(-1,1),(10,0),(1.2,0)]:
   with self.assertRaises(ValueError):predict({},a,b)
 def test_copy_domain(self):
  from research.e3b.copy.autonomous import predict
  for value in ('AA','a',3):
   with self.assertRaises(ValueError):predict({},value)
 def test_recorded_evidence(self):
  from research.e3b.audit import evidence,read,HERE
  self.assertEqual(evidence(),read(HERE/'audit.json'))
 def test_altered_coefficients(self):
  from research.e3b import audit
  from unittest.mock import patch
  original=audit.read
  def changed(path):
   data=original(path)
   if str(path).endswith('e3b/models.json'):data['derived']['coefficients'][0]+=1
   return data
  with patch.object(audit,'read',side_effect=changed),self.assertRaises(ValueError):audit.evidence()
