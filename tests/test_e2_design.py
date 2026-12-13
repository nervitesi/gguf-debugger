import importlib.util
import os
import unittest

from research.e2 import design as d


class Design(unittest.TestCase):
    def test_partitions_are_disjoint(self):
        d.registered()
        groups = [d.cases(s) for s in d.NAMES]
        self.assertEqual(list(map(len,groups)), [112,40,96])
        for i, rows in enumerate(groups):
            names = {a for v in rows for a in v['arguments']}
            used = {a for group in groups[:i] for v in group for a in v['arguments']}
            self.assertFalse(names & used)
            for x in rows:
                if x['family'] != 'guard':
                    self.assertNotIn(x['prefix'], d.example(x).split('Now complete')[0])

    def test_factorial(self):
        for split in d.NAMES:
            rows = d.cases(split)
            for i in range(len(d.NAMES[split])):
                group = [v for v in rows if v['group']==i and v['family']=='near']
                self.assertEqual({(v['wording'],v['suffix'],v['side']) for v in group},
                                 {(w,n,s) for w in (0,1) for n in (0,1) for s in (0,1)})
                for x,y in zip(group[::2],group[1::2]):
                    self.assertEqual((x['pair'],x['left']), (y['pair'],y['left']))
                    self.assertEqual(x['ref'].replace(' <=', ' <'), y['ref'])
                    self.assertNotEqual(x['prompt'], y['prompt'])
                    self.assertEqual(x['prefix'], y['prefix'])
                self.assertEqual(len({v['ref'] for v in group}), 2)


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'numpy')
class Probes(unittest.TestCase):
    def test_swapping_sign_and_placebo(self):
        from research.e2.localize import intervention
        def frame(val):
            return dict(le=val,lt=0)
        rows = [dict(frames=[frame(d)], swap=[dict(swap=frame(-d),noise=frame(d),norm=1)]) for d in [1,-1]]
        a = intervention(rows,0)
        self.assertEqual((a['both'],a['changed_sign'],a['effect']), (1,2,2))
        self.assertEqual(a['first'],a['second'])

    def test_no_residual_selection(self):
        from research.e2.localize import select
        nodes = [dict(fork=dict(order=.5),patch=dict(effect=i)) for i in range(48)]
        self.assertEqual(select(nodes),(23,True))
        nodes[4]['fork']['order']=.75
        self.assertEqual(select(nodes),(4,False))

    def test_permutation_and_name_control(self):
        from research.e2.localize import labels, surface, stats
        fit, dev = [[v for v in d.cases(s) if v['family']=='near'] for s in ['fit','dev']]
        y = labels(len(fit))
        self.assertEqual(y.shape,(96,100))
        self.assertTrue((y[::2]+y[1::2]==0).all())
        self.assertEqual(stats(*surface(fit,dev,True),y)[0]['order'],.5)


@unittest.skipUnless(os.environ.get('E2_NATIVE_TEST')=='1', 'explicit local GGUF test')
class Native(unittest.TestCase):
    def test_bidirectional_patch_and_cache(self):
        import numpy as np
        from research.e2.lab import Worker
        u,v = d.cases('fit')[:2]
        for backend in d.BACKENDS:
            with Worker(backend,'inspect') as runner:
                row, states = runner.fork(u,True)
                mate, other = runner.fork(v,True)
                swap, again = runner.fork(u,True,donor=other[-1].tolist(),seed=1)
                self.assertTrue(np.array_equal(again,states))
                self.assertEqual(row['frames'][-1], swap['sham'])
                self.assertEqual(swap['swap'][-1]['swap'],mate['frames'][-1])
                after,_ = runner.fork(u)
                self.assertEqual(row,after)
            with Worker(backend) as runner:
                plain, _ = runner.fork(u)
                self.assertEqual(row,plain)
