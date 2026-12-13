import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from experiments import coordinate_refresh_study as study


class CoordinateRefreshStudyTests(unittest.TestCase):
    def fixture(self,root):
        factors=[{'target':t,'boost':b,'direction':d} for t,b,d in [(366,5.7,[1.,0.,0.]),(2651,2.,[0.,1.,0.]),(3647,2.33,[0.,0.,1.])]]
        boosts={str(f['target']):f['boost'] for f in factors}
        cases=[{'trace_file':f'dev{i}','role':'preserve','target_token_ids':[11,151645],'frame_roles':['preserve','preserve']} for i in range(24)]
        inputs={'cases':cases,'calibration_trace_files':['cal1','cal2'],'columns':list(range(512)),
                'max_trace_count':24,'max_hard_points':128,'max_source_logits':24000000,'retained_responses':boosts}
        prior={'inputs':inputs,'columns':list(range(512)),'factors':factors}
        path=root/'prior.json';path.write_text(json.dumps(prior))
        p={'prior_plan_file':str(path),'columns':list(range(27,539)),'retained_responses':boosts}
        return prior,p

    def test_only_coordinate_membership_changes_with_complete_cases_EOS_calibration_and_exact_boosts_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior,p=self.fixture(Path(tmp));args=study.plan_arguments(prior,p)
            self.assertEqual({k:v for k,v in args.items() if k!='columns'},{k:v for k,v in prior['inputs'].items() if k!='columns'})
            self.assertEqual(len(args['cases']),24);self.assertTrue(all(c['target_token_ids'][-1]==151645 for c in args['cases']))
            self.assertEqual(len(set(args['columns'])&set(prior['columns'])),485)
            for change in ({'columns':list(range(512))},{'columns':[1]*512},{'retained_responses':{'366':0.}}):
                with self.assertRaises(AssertionError):study.plan_arguments(prior,{**p,**change})

    def invoke(self,root,mutate=None):
        prior,p=self.fixture(root);args=study.plan_arguments(prior,p)
        artifact={'inputs':deepcopy(args),'columns':p['columns'],'checks':[{}]*121,'factors':deepcopy(prior['factors']),'delta_l2':1.}
        if mutate:mutate(artifact)
        receipt=root/'new.json';receipt.write_text(json.dumps(artifact));calls=[]
        class Session:
            async def initialize(self):pass
            async def call_tool(self,name,args,**kwargs):
                calls.append((name,args));return SimpleNamespace(isError=False,structuredContent={'recording_file':str(receipt)} if len(calls)==1 else {'file':'new.gguf','sha256':'a'*64})
        @asynccontextmanager
        async def transport(*args,**kwargs):yield(None,None)
        @asynccontextmanager
        async def client(*args,**kwargs):yield Session()
        with mock.patch.object(study,'stdio_client',transport),mock.patch.object(study,'ClientSession',client):
            if mutate:
                with self.assertRaises(AssertionError):asyncio.run(study.derive(root,p))
            else:asyncio.run(study.derive(root,p))
        return calls

    def test_single_actual_orchestration_is_plan_then_export_not_an_adaptive_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);calls=self.invoke(root)
            self.assertEqual([c[0] for c in calls],['model_plan_float_ffn_response','model_export_float_ffn_response'])
            self.assertEqual(calls[0][1]['columns'],list(range(27,539)))
            result=json.loads((root/'plan-results.json').read_text());self.assertTrue(result['all121_hard_states_and16cal_exactly_retained'])

    def test_tampered_case_or_direction_is_refused_before_export(self):
        for mutate in (lambda a:a['inputs']['cases'].pop(),lambda a:a['factors'][0]['direction'].__setitem__(0,99.)):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);calls=self.invoke(root,mutate)
                self.assertEqual(len(calls),1);self.assertFalse((root/'plan-results.json').exists())

    def test_attempt_marker_blocks_scientific_restart_before_MCP(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'plan-attempt.json').write_text('{}')
            with mock.patch.object(study,'verify',return_value={}),mock.patch.object(study,'derive') as derive:
                with self.assertRaisesRegex(ValueError,'second scientific'):study.plan(root)
            derive.assert_not_called()

    def test_unsupported_candidate_does_not_erase_independently_verified_baseline_or_become_a_confirmed_loss(self):
        from experiments.audit_coordinate_refresh import independent_scores
        task={'name':'case','examples':[{},{}],'stress_examples':[{}]}
        before={'primary':{'status':'pass','examples':[{'passed':True},{'passed':True}]},'stress':{'status':'uncovered_by_independent_subset'}}
        after={'primary':{'status':'uncovered_by_independent_subset'},'stress':{'status':'pass','examples':[{'passed':True}]}}
        records=[{'task':'case','backend':b,'source':before,'candidate':after} for b in ('CPU','Metal')]
        scores=independent_scores(records,{'case':task},('source','candidate'))
        for value in scores.values():
            self.assertEqual(value['source'],{'passed':2,'failed':0,'unknown':1,'total':3})
            self.assertEqual(value['candidate'],{'passed':1,'failed':0,'unknown':2,'total':3})

    def test_same_task_name_in_different_cohorts_has_separate_example_counts(self):
        from experiments.audit_coordinate_refresh import independent_scores
        tasks={('first','same'):{'examples':[{},{}]},('second','same'):{'examples':[{}]}}
        rows=[{'group':g,'task':'same','backend':'CPU','source':{'primary':{'status':'pass','examples':[{'passed':True}]*n},'stress':None}}
              for g,n in (('first',2),('second',1))]
        result=independent_scores(rows,tasks,('source',));self.assertEqual(result['CPU']['source']['passed'],3);self.assertEqual(result['CPU']['source']['total'],3)

    def test_independent_counts_match_published_v91_baselines_and_keep_original_four_unknowns(self):
        from experiments.audit_coordinate_refresh import independent_scores
        root=Path(__file__).resolve().parents[1]
        p=json.loads((root/'experiments/later-branch-guard-v91-protocol.json').read_text())
        a=json.loads((root/'experiments/later-branch-guard-v91-audit.json').read_text())
        tasks={(g,t['name']):t for g,ts in p['groups'].items() for t in ts}
        known=independent_scores(a['known'],tasks,('source','candidate'))
        rows=[]
        for task in p['evaluation']:
            for backend in ('CPU','Metal'):
                rows.append({'task':task['name'],'backend':backend,**{label:next(v for v in a['fresh'] if v['task']==task['name'] and v['backend']==backend and v['model']==label) for label in ('source','candidate')}})
        fresh=independent_scores(rows,{t['name']:t for t in p['evaluation']},('source','candidate'))
        for backend in ('CPU','Metal'):
            self.assertEqual(known[backend]['source']['passed'],786);self.assertEqual(known[backend]['candidate']['passed'],797)
            self.assertEqual(known[backend]['source']['unknown'],4);self.assertEqual(known[backend]['candidate']['unknown'],4)
            self.assertEqual(fresh[backend]['source']['passed'],55);self.assertEqual(fresh[backend]['candidate']['passed'],57)
            self.assertEqual(known[backend]['source']['total']+fresh[backend]['source']['total'],1167)
