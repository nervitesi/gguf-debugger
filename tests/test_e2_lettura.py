import base64
import copy
import math
import unittest

from research.e2.design import NAMES, cases
from research.e2.lettura import audit, design, policy
from research.e2.score import assess
from research.e2.verify import read


class FirstComparison(unittest.TestCase):
    def test_published_comparisons_and_all_replays(self):
        x = audit.audit()
        self.assertEqual(x,read('lettura/report.json'))
        for backend in ('cpu','metal'):
            data = x['new'][backend]
            self.assertEqual(sum(m['n'] for m in data.values() if 'arms' in m),120)
            self.assertEqual(len(data['near']['vs_greedy']['group_deltas']),12)
            self.assertEqual(len(data['reverse']['vs_greedy']['group_deltas']),12)
            self.assertEqual(data['guard']['activated'],0)

    def test_new_partitions(self):
        new = design.tasks('new')
        old = [v for k in NAMES for v in cases(k)]
        self.assertEqual(len(new),120)
        self.assertFalse({x for t in new for x in t['arguments']} & {x for t in old for x in t['arguments']})
        self.assertEqual(design.partitions(),read('lettura/frozen.json')['tasks'])
        for t in new:
            if t['section']=='guard':
                continue
            a,b = t['arguments']
            first = not t['side']
            mirror = t['section']=='reverse'
            op = '>' if t['section']=='far' else '<'
            op += '=' if first!=mirror else ''
            left,right = (b,a) if mirror else (a,b)
            text = ('' if mirror else ' '+left+' if')+f' abs({left}) {op} abs({right}) else {right}'
            self.assertTrue(assess(t,text,True)['ok'])
            other = text.replace(op,op[0] if len(op)==2 else op+'=')
            self.assertEqual(assess(t,other,True)['passed'],157)

    def test_policy_scope(self):
        self.assertIsNone(policy.decide(0,366,1.,1.))
        self.assertIsNone(policy.decide(4,366,.499,1.))
        self.assertIsNone(policy.decide(4,2000,1.,1.))
        for inclusive, strict in design.OPS:
            for winner in (inclusive,strict):
                for value in (0., .1, -.1):
                    r = policy.decide(7,winner,.5,value)
                    self.assertEqual({r['greedy'],r['flip']},{inclusive,strict})
                    self.assertEqual(r['probe'],inclusive if value>0 else strict if value<0 else winner)
                    if value:
                        self.assertNotEqual(r['probe'],r['opposite'])
        with self.assertRaises(ValueError):
            policy.decide(1,366,1.,math.nan)

    def test_fit_and_corruption(self):
        data = read('lettura/fit-x.json')
        p = audit.frozen()
        self.assertEqual(audit.check_fit(p,data)['count'],96)
        bad = dict(p,intercept=p['intercept']+.001)
        with self.assertRaisesRegex(ValueError, 'ridge mismatch'):
            audit.check_fit(bad,data)

    def test_text_oracle(self):
        x = audit.oracle()
        self.assertEqual(x['cpu'],x['metal'])
        self.assertEqual(len(x['cpu']['tie_only']),24)
        self.assertEqual(x['cpu']['pairs'],29)
        self.assertEqual(x['cpu']['functions'],60)

    def test_recorded_decision(self):
        doc = read('lettura/old-metal.json')
        p = audit.frozen()
        pieces = {int(k):bytes.fromhex(v) for k,v in doc['pieces'].items()}
        i = next(i for i,row in enumerate(doc['rows']) if row['alternate']['selected'])
        task = design.tasks('old')[i]
        row = doc['rows'][i]
        audit.evaluate_row(task,row,p,pieces,False)
        for key in ('winner','state','token','second_edit','mode'):
            bad = copy.deepcopy(row)
            path = bad['alternate']
            if key=='winner':
                path['winners'][0] += 1
            if key=='state':
                path['observations'][0]['state'] = base64.b64encode(bytes(4*896)).decode()
            if key=='token':
                path['text'] += ' extra'
            if key=='second_edit':
                path['generated'][-1] += 1
            if key=='mode':
                path['selected']['probe'] = -1
            with self.assertRaises(ValueError):
                audit.evaluate_row(task,bad,p,pieces,False)

    def test_pairing_by_group(self):
        rows = []
        for v in design.tasks('new'):
            if v['section']!='near':
                continue
            data = {k:dict(id=v['id'],grade=dict(ok=(k=='probe')),changed=False,fired=False)
                    for k in audit.METHODS}
            rows.append((v,data))
        result = audit.section_summary(rows,'near')
        self.assertEqual(result['vs_greedy']['group_deltas'],[2]*12)
        self.assertEqual(result['vs_greedy']['p'],2/4096)
        rows[0][1]['probe']['grade']['ok']=False
        self.assertEqual(audit.section_summary(rows,'near')['arms']['probe']['pairs'],23)
        with self.assertRaises(ValueError):
            audit.section_summary(rows[1:],'near')
