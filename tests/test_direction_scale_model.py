import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from experiments.direction_scale_model import inherited_cohorts,export,validate
from experiments.audit_direction_scale_model import aggregate_scores,aggregate_whole_tasks


class DirectionScaleModelTests(unittest.TestCase):
    def test_real_saved_cohorts_cover_all1339_and_three_baselines_without_missing_or_duplicate_keys(self):
        root=Path(__file__).resolve().parents[1]
        p=json.loads((root/'experiments/readout-margin-v97-model-protocol.json').read_text());r=json.loads((root/'experiments/readout-margin-v97-model-results.json').read_text())
        groups,*maps=inherited_cohorts(p,r)
        self.assertEqual(sum(map(len,groups.values())),180)
        self.assertEqual(sum(len(t['examples'])+len(t.get('stress_examples',[])) for ts in groups.values() for t in ts),1339)
        for rows in maps:
            self.assertEqual(set(rows),set(groups))
            for group,tasks in groups.items():
                keys=[(v['task'],v['backend']) for v in rows[group]]
                self.assertEqual(len(keys),len(set(keys)))
                self.assertEqual(set(keys),{(t['name'],backend) for t in tasks for backend in ('CPU','Metal')})
        self.assertEqual(2*(28+16)+2*180+4*2*10,528)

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
            with mock.patch('experiments.direction_scale_model.verify',return_value={}),mock.patch('experiments.direction_scale_model.materialize',side_effect=AssertionError('must not run')):
                with self.assertRaisesRegex(ValueError,'second export'):export(d)
            (d/'results.json').write_text('{}');planned={'export':{'file':'unused'},'plan':{'candidate_sha256':'x'}}
            with mock.patch('experiments.direction_scale_model.verify',return_value={}),mock.patch('experiments.direction_scale_model.read',return_value=planned),mock.patch('experiments.direction_scale_model.sha',return_value='x'),mock.patch('experiments.direction_scale_model.native',side_effect=AssertionError('must not run')):
                with self.assertRaisesRegex(ValueError,'restart'):validate(d)
