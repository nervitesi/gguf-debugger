import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from experiments.guarded_response_model import inherited_cohorts,export,validate
from experiments.audit_guarded_response_model import aggregate_scores,aggregate_whole_tasks


class GuardedResponseModelTests(unittest.TestCase):
    def test_real_saved_cohorts_cover_all1427_and_three_baselines_without_missing_or_duplicate_keys(self):
        root=Path(__file__).resolve().parents[1]
        p=json.loads((root/'experiments/direction-scale-v98-model-protocol.json').read_text());r=json.loads((root/'experiments/direction-scale-v98-model-results.json').read_text())
        groups,*maps=inherited_cohorts(p,r)
        self.assertEqual(sum(map(len,groups.values())),190)
        self.assertEqual(sum(len(t['examples'])+len(t.get('stress_examples',[])) for ts in groups.values() for t in ts),1427)
        for rows in maps:
            self.assertEqual(set(rows),set(groups))
            for group,tasks in groups.items():
                keys=[(v['task'],v['backend']) for v in rows[group]]
                self.assertEqual(len(keys),len(set(keys)))
                self.assertEqual(set(keys),{(t['name'],backend) for t in tasks for backend in ('CPU','Metal')})
        self.assertEqual(2*(28+8+16)+2*190+4*2*10,564)

    def test_fresh_and_known_counts_include_all_four_models_and_unknown_never_becomes_a_gain(self):
        def result(flags):return {'primary':{'status':'pass' if all(flags) else 'fail','examples':[{'passed':v} for v in flags]},'stress':None}
        models={'source':result([True,False]),'incumbent':result([True,True]),'v97':result([False,True]),'candidate':{'primary':{'status':'uncovered_by_independent_subset'},'stress':None}}
        known=[{'group':'g','task':'old','backend':'CPU',**models}];fresh=[{'task':'new','backend':'CPU',**models}]
        task={'examples':[{},{}],'stress_examples':[]}
        scores=aggregate_scores(known,fresh,{('g','old'):task},{'new':task});whole=aggregate_whole_tasks(known,fresh)
        for suite in ('known','fresh'):
            self.assertEqual(set(scores[suite]['CPU']),{'source','incumbent','v97','candidate'})
            self.assertEqual(scores[suite]['CPU']['v97']['passed'],1)
            self.assertEqual(scores[suite]['CPU']['incumbent']['passed'],2)
            self.assertEqual(scores[suite]['CPU']['candidate']['unknown'],2)
            self.assertEqual(scores[suite]['CPU']['source']['passed'],1)
            self.assertEqual(set(whole[suite]['CPU']),{'source','incumbent','v97','candidate'})
            self.assertEqual(whole[suite]['CPU']['incumbent'],1);self.assertEqual(whole[suite]['CPU']['v97'],0)

    def test_existing_export_attempt_and_native_results_cannot_repeat_real_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);(d/'export-attempt.json').write_text('{}')
            with mock.patch('experiments.guarded_response_model.verify',return_value={}),mock.patch('experiments.guarded_response_model.materialize',side_effect=AssertionError('must not run')):
                with self.assertRaisesRegex(ValueError,'second export'):export(d)
            (d/'results.json').write_text('{}');planned={'export':{'file':'unused'},'plan':{'candidate_sha256':'x'}}
            with mock.patch('experiments.guarded_response_model.verify',return_value={}),mock.patch('experiments.guarded_response_model.read',return_value=planned),mock.patch('experiments.guarded_response_model.sha',return_value='x'),mock.patch('experiments.guarded_response_model.native',side_effect=AssertionError('must not run')):
                with self.assertRaisesRegex(ValueError,'restart'):validate(d)

    def test_fixed_directions_allow_new_U_but_refuse_new_D_boost_or_support(self):
        from copy import deepcopy
        from experiments.guarded_response_model import fixed_factors
        prior={'columns':[1,2],'factors':[{'target':7,'source_token_id':3,'boost':2.,'direction':[1.,0.],'solution':[1.,2.]}]}
        plan=deepcopy(prior);plan['factors'][0]['solution']=[5.,6.]
        self.assertEqual(fixed_factors(prior,plan),plan['factors'])
        for key,value in [('direction',[0.,1.]),('boost',3.),('target',8),('source_token_id',4)]:
            bad=deepcopy(plan);bad['factors'][0][key]=value
            with self.assertRaises(ValueError):fixed_factors(prior,bad)
        bad=deepcopy(plan);bad['columns']=[1,3]
        with self.assertRaises(ValueError):fixed_factors(prior,bad)

    def test_real_composite_receipt_keeps_all121_old_checks_and_adds_exact8_guards(self):
        from experiments.guarded_response_model import composite_receipt
        root=Path(__file__).resolve().parents[1]
        sp=json.loads((root/'traces/guarded-response/research-v104/protocol.json').read_text())
        a=json.loads(Path(sp['v97_receipt']).read_text())
        r=composite_receipt({'source':sp['source'],'prior_plan_file':sp['v97_receipt'],'guard_cases':sp['guards']})
        self.assertEqual(r['cases'][:24],a['cases']);self.assertEqual(r['checks'][:121],a['checks'])
        self.assertEqual(len(r['checks']),129);self.assertEqual(len(r['cases']),32)
        self.assertEqual(len(r['calibration_cases']),16);self.assertEqual(r['inputs']['max_hard_points'],192)
        self.assertEqual(r['inputs']['max_trace_count'],32)
        for check,guard in zip(r['checks'][121:],sp['guards']):
            self.assertEqual(check['trace'],guard['trace_file']);self.assertEqual(check['role'],'preserve')
            self.assertEqual(check['desired_token'],guard['target_token_ids'][0]);self.assertIsNone(check['target'])
        self.assertEqual(len(r['source_checks']),145)
