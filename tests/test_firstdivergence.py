import unittest
from research.firstdivergence.run import first
from research.firstdivergence.design import cases
from research.e2.score import assess
class Divergence(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(first([4,8],[5,8]),0)
        self.assertEqual(first([4,8],[4,9]),1)
        self.assertIsNone(first([4,8],[4,8]))
    def test_equivalent_expression_is_correct(self):
        v=cases('test')[0];a,b=v['arguments']
        alternative=f' {b} if abs({b}) < abs({a}) else {a}'
        self.assertNotEqual(alternative,v['ref'])
        self.assertTrue(assess(v,alternative,True)['ok'])
    def test_reference_answers(self):
        for v in cases('test'):self.assertTrue(assess(v,v['ref'],True)['ok'])
    def test_published_audit_and_altered_first_position(self):
        from research.firstdivergence.verify import verify
        from research.firstdivergence import audit
        from unittest.mock import patch
        self.assertTrue(verify())
        original=audit.read
        def changed(path):
            doc=original(path)
            if str(path).endswith('cpu.json'):doc['rows'][0]['first']=7
            return doc
        with patch.object(audit,'read',side_effect=changed),self.assertRaises(ValueError):audit.run()
