import ast
import hashlib
import importlib.util
import tempfile
from pathlib import Path
import unittest

from research.e2 import adapter, design as d, score


class Score(unittest.TestCase):
    def test_reference(self):
        for split in d.NAMES:
            for v in d.cases(split):
                grade=score.assess(v,v['ref'],True)
                self.assertEqual(grade,dict(ok=True,reason='ok',passed=169))

    def test_strict_outcomes(self):
        u,v=d.cases('test')[:2]
        self.assertFalse(score.assess(u,v['ref'],True)['ok'])
        self.assertFalse(score.assess(u,u['ref'],False)['ok'])
        self.assertFalse(score.assess(u,u['ref']+'\nprint(0)',True)['ok'])
        self.assertFalse(score.assess(u,' unknown()',True)['ok'])
        self.assertTrue(score.assess(u,' min(x0, x1, key=abs)',True)['ok'])
        self.assertFalse(score.assess(u,' min(x1, x0, key=abs)',True)['ok'])

    def test_pair_is_not_two_independent_cases(self):
        tasks=d.cases('test')
        def group(ok):
            return [dict(id=v['id'],grade=dict(ok=ok)) for v in tasks]
        a,b=group(True),group(False)
        cmp=score.compare(tasks,a,b)
        self.assertEqual(len(cmp['gained']),32)
        self.assertEqual(cmp['group_deltas'],[4]*8)
        self.assertEqual(cmp['p'],2/256)
        self.assertEqual(score.compare(tasks,a,a)['p'],1)
        a[0]['grade']['ok']=False
        self.assertEqual(len(score.compare(tasks,a,b)['gained']),31)

    def test_fixed_ranking(self):
        def key(p,g,b):
            return score.selection(dict(near=dict(pairs=p,fork_pairs=b),guard=dict(functions=g)))
        self.assertGreater(key(1,0,0),key(0,8,16))
        self.assertGreater(key(1,1,1),key(1,0,16))
        self.assertGreater(key(1,1,2),key(1,1,1))

    def test_adapter_format(self):
        from gguf_debugger.reader import GGUF
        with tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/'l.gguf'
            z=[.125]*1792
            key=adapter.export(dst,14,z,z)
            self.assertEqual(key,hashlib.sha256(adapter.gguf(14,z,z)).hexdigest())
            with GGUF(dst) as f:
                self.assertEqual(f.tensor('blk.14.attn_output.weight.lora_a')['dimensions'],[896,2])
                self.assertEqual(f.tensor('blk.14.attn_output.weight.lora_b')['dimensions'],[2,896])
            with self.assertRaises(FileExistsError):
                adapter.export(dst,14,z,z)
            with self.assertRaises(ValueError):
                adapter.gguf(14,z,z[:-1]+[float('nan')])


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'numpy')
class Solve(unittest.TestCase):
    def test_low_rank_recovery(self):
        import numpy as np
        from research.e2.direct import reduced_rank
        rng=np.random.default_rng(42)
        x=rng.normal(size=(80,12))
        truth=rng.normal(size=(12,2)) @ rng.normal(size=(2,7))
        y=x@truth
        a,b,info=reduced_rank(x,y,1+rng.random(len(x)),0.)
        np.testing.assert_allclose(a.T@b.T,truth,atol=1e-10)
        self.assertAlmostEqual(info['rank_energy'],1.)
