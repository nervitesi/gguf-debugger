import unittest
from research.stopcode.policy import boundary, decide


class Stop(unittest.TestCase):
    def test_partial(self):
        self.assertIsNone(boundary(' (x +\n'))
        self.assertIsNone(boundary(' a if x\n'))
        self.assertEqual(boundary(' (x +\n y)\nmore'),9)
        self.assertIsNone(boundary(' x + y'))

    def test_external(self):
        self.assertEqual(decide('stop','',' x',' + y\n\n'),{'stop':True,'cut':6})
        self.assertFalse(decide('base','',' x','\n'))

    def test_guard_and_reversal(self):
        prompt='Compare abs(x) and abs(y). Return the input with the smaller absolute value, preserving that input’s sign. Equal absolute values favor y.'
        self.assertEqual(decide('both',prompt,' y if abs(y)',' <'),{'replace':' <='})
        self.assertFalse(decide('both','Return the minimum.','',' min'))
        self.assertFalse(decide('stop',prompt,'',' min'))

    def test_decision_replay(self):
        from research.stopcode.audit import check, cases
        v = cases('test')[0]
        row = dict(id=v['id'], events=[dict(piece=' x\n',end=False,command={})])
        with self.assertRaisesRegex(ValueError, 'decision'):
            check(v,row,'stop')

    def test_published_results(self):
        from research.stopcode.audit import audit, read, HERE
        self.assertEqual(audit(),read(HERE/'audit.json'))
