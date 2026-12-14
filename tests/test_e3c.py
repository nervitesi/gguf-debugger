import unittest
from research.e3c.design import cases
class Design(unittest.TestCase):
 def test_counts(self):
  self.assertEqual([len(cases(s)) for s in ('fit','dev','test')],[12,7,12])
  self.assertEqual(len({x['prompt'] for s in ('fit','dev','test') for x in cases(s)}),31)
 def test_answers(self):
  for s in ('fit','dev','test'):
   for v in cases(s):self.assertIn(v['answer'],'ABCDEFGHIJKLMNOPQRSTUVWXYZ');self.assertIn(' '+v['answer']+'.',v['prompt'])
 def test_audit(self):
  from research.e3c.audit import evidence,read,HERE
  self.assertEqual(evidence(),read(HERE/'audit.json'))
 def test_reject_altered_choice(self):
  from research.e3c import audit
  from unittest.mock import patch
  original=audit.read
  def changed(path):
   doc=original(path)
   if str(path).endswith('selection.json'):doc['index']=8
   return doc
  with patch.object(audit,'read',side_effect=changed),self.assertRaises(ValueError):audit.evidence()
