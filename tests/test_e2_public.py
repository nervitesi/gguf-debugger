from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import unittest

from research.e2 import closure, design as d, verify, view


class Public(unittest.TestCase):
    def test_precision_crossover_and_failed_controls(self):
        trial=verify.read('precision.json')
        summary=closure.precision(trial)
        self.assertEqual(summary['batches_with_ties'],[1,8,9,16])
        self.assertEqual(summary['batches_with_nan'],[17,62])
        self.assertEqual(summary,verify.read('closure.json')['precision'])
        for key in ('metal_16','metal_17','up_20_metal','up_21_cpu'):
            other=copy.deepcopy(trial)
            other['runs'][key]['nodes']['ffn_swiglu-0']['max']+=1
            with self.assertRaisesRegex(ValueError,'precision node'):
                closure.precision(other)
        trial['runs']['metal_17_plain']['nan']=0
        with self.assertRaisesRegex(ValueError,'observer parity'):
            closure.precision(trial)

    def test_uniform_softmax_and_gates(self):
        doc=verify.read('ones.json')
        receipt=verify.read('closure.json')
        self.assertEqual(receipt['ones'],closure.uniform_weights(doc))
        doc['runs']['readout']['cpu']['rows'][1]['spans'][0]=.001
        with self.assertRaisesRegex(ValueError,'uniform vocabulary'):
            closure.uniform_weights(doc)
        for backend in d.BACKENDS:
            report=closure.by_wording(backend)
            self.assertEqual(receipt['wording'][backend],report)
            self.assertEqual(report['ordinal']['pairs'],7)
            self.assertEqual(report['name']['pairs'],0)
            self.assertEqual(report['detector'],dict(free=34,fork=64,early=0))

    def test_published_results(self):
        r=verify.verify()
        self.assertEqual(r,verify.read('audit.json'))
        self.assertEqual(r['agreement']['free_n'],848)
        self.assertEqual(r['agreement']['logit_pairs'],779431680)
        self.assertEqual(r['comparisons']['cpu']['direct_vs_trained']['near']['p'],.125)
        self.assertEqual(r['trace_rows'],280)

    def test_mismatched_response_rejected(self):
        v=d.cases('test')[0]
        r=verify.read('runs/cpu-trained.json')['rows'][0]
        vocab={int(k):bytes.fromhex(x) for k,x in verify.read('backend.json')['pieces'].items()}
        verify.check_row(v,r,vocab,False)
        for bad in (dict(r,text=v['ref']),dict(r,prefix=not r['prefix']),
                    dict(r,ended=False),dict(r,gap=r['gap']+.05),dict(r,operators=r['operators'][::-1])):
            with self.assertRaises(ValueError):
                verify.check_row(v,bad,vocab,False)

    def test_anti_adapter(self):
        a=verify.read('weights.json')['adapters']['trained']
        b=verify.read('inverse-weights.json')['adapters']['negative']
        self.assertEqual(a['a'],b['a'])
        self.assertEqual(a['b'],[-v for v in b['b']])

    def test_view_matches_data(self):
        from research.e2.mappa.build import CSS, OUTPUT, page
        src=(d.HERE/'atlas.html').read_text()
        self.assertEqual(src,view.html())
        self.assertEqual(OUTPUT.read_text(),page())
        self.assertEqual(page().replace(CSS,''),src)
        self.assertNotIn('@@E2@@',src)
        self.assertNotIn('fetch(',src)
        self.assertNotIn('<script src=',src)
        table=view.payload()
        self.assertEqual(len(table['atlas']['test-metal']['nodes']),48)
        self.assertEqual(table['atlas']['test-cpu']['nodes'][14]['both'],16)
        self.assertTrue(all(len(item['heads'])==14 for item in
                            [verify.read('heads-dev.json'),verify.read('heads-test.json')]))

    def test_symmetry(self):
        doc=verify.read('ones.json')
        self.assertEqual(doc['program'],d.sha(d.HERE/'ones.py'))
        for b in d.BACKENDS:
            self.assertTrue(doc['runs']['readout'][b]['finite'])
            self.assertTrue(all(row['distinct_last']==1 for row in doc['runs']['readout'][b]['rows']))
            self.assertTrue(all(row['distinct_last']>1 for row in doc['runs']['lora_ones'][b]['rows']))
        for k in ['ones','f32']:
            self.assertEqual(doc['runs'][k]['count'],630167424)
            for row in doc['runs'][k]['cpu']['rows']:
                self.assertEqual(row['winners'],[0]*row['steps'])
                self.assertEqual(max(row['spans']),0)
                self.assertAlmostEqual(row['top_probability_last'],1/151936)
            gpu=doc['runs'][k]['metal']
            self.assertFalse(gpu['finite'])
            self.assertEqual(gpu['diagnostic']['first_observed'],'ffn_out-0')


@unittest.skipUnless(importlib.util.find_spec('numpy'),'numerics')
class Reverse(unittest.TestCase):
    def test_full_rank(self):
        import numpy as np
        from research.e2.invert import solve
        rng=np.random.default_rng(411)
        x=rng.normal(size=(90,23))
        w=rng.normal(size=(23,2)) @ rng.normal(size=(2,11))
        a,b,info=solve(x,x@w)
        self.assertEqual(info['rank_x'],23)
        np.testing.assert_allclose(a.T@b.T,w,atol=1e-10)

    def test_unobserved_coordinates(self):
        import numpy as np
        from research.e2.invert import solve
        rng=np.random.default_rng(43)
        x=rng.normal(size=(30,7))
        x[:,-2:]=0
        y=x @ rng.normal(size=(7,2))
        a,b,r=solve(x,y)
        self.assertEqual(r['rank_x'],5)
        np.testing.assert_allclose(x@a.T@b.T,y,atol=1e-9)
        np.testing.assert_allclose(a[:,-2:],0,atol=1e-9)
        with self.assertRaises(ValueError):
            solve(np.zeros((10,5)),np.ones((10,3)))
