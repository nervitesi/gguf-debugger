import unittest
from research.e3.design import pilot,partition
from research.e3.autonomous import predict
class E3(unittest.TestCase):
 def test_partitions(self):
  sets=[{(v['a'],v['b']) for v in partition(s)} for s in ('fit','dev','test')]
  self.assertEqual(list(map(len,sets)),[60,20,20])
  self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
  self.assertEqual(len(set.union(*sets)),100)
 def test_pilot(self):
  rows=pilot();self.assertEqual(len(rows),48)
  for v in rows:self.assertEqual(v['answer'],('A','B')[(v['a']<v['b'])^v['mapping']])
 def test_bounds(self):
  with self.assertRaises(ValueError):predict({},10,0)
  with self.assertRaises(ValueError):predict({},True,0)
 def test_evidence(self):
  from research.e3.audit import evidence,read,HERE
  self.assertEqual(evidence(),read(HERE/'audit.json'))
 def test_reject_altered_coefficients(self):
  from research.e3 import audit
  from unittest.mock import patch
  original=audit.read
  def changed(path):
   doc=original(path)
   if str(path).endswith('models.json'):doc['derived']['weights'][0]+=1
   return doc
  with patch.object(audit,'read',side_effect=changed),self.assertRaises(ValueError):audit.evidence()
