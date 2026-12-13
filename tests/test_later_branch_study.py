import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from experiments import later_branch_study as study
from experiments.audit_full_response import semantic

class LaterBranchStudyTests(unittest.TestCase):
    def test_fresh12th84_references_are_correct_and_not_previous_eval(self):
        from experiments.later_branch_cohort import fresh_tasks
        from experiments.full_response_cohort import fresh_tasks as old_tasks
        from gguf_debugger.python_cases import evaluate_python_cases
        tasks=fresh_tasks();self.assertFalse({t['prompt'] for t in tasks}&{t['prompt'] for t in old_tasks()});count=0
        for t in tasks:
            rec={'evaluation':evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])}
            for stress,examples in ((False,t['examples']),(True,t['stress_examples'])):
                if examples:
                    result=semantic(rec,t,stress);self.assertEqual(result['status'],'pass');count+=len(result['examples'])
        self.assertEqual(count,84)

    def test_guard_requires_full13EOS_development_and_excludes_evaluation(self):
        case={'trace_file':'CPU','role':'preserve','target_token_ids':[621,220,15,476,897,366,220,15,770,481,21,16,151645],'frame_roles':['preserve']*13};p={'task':'dev_zero_or_negative_61','case':case,'evaluation_track_EXCLUDED_from_proposed_fit':True,'source_correct_full_natural_reply_including_EOS':True};self.assertEqual(study.canonical_guard(p),case)
        for update in ({'evaluation_track_EXCLUDED_from_proposed_fit':False},{'task':'signed_unit_marker'},{'case':{**case,'target_token_ids':case['target_token_ids'][:-1]}},{'case':{**case,'frame_roles':['preserve']*12+['edit']}}):
            with self.assertRaises(AssertionError):study.canonical_guard({**p,**update})

    def test_actual_plan_orchestration_keeps108old_states_all3boosts_and_adds_only_fullCPUguard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cases=[{'trace_file':f'old{i}'} for i in range(23)];factors=[{'target':t,'boost':b,'direction':d} for t,b,d in [(366,5.7,[1.,0.,0.]),(2651,2.,[0.,1.,0.]),(3647,2.33,[0.,0.,1.])]];prior={'inputs':{'cases':cases,'calibration_trace_files':['cal']},'columns':[0,1,2],'factors':factors};path=root/'old.json';path.write_text(json.dumps(prior));guard={'trace_file':'guardCPU','role':'preserve','target_token_ids':[621]*12+[151645],'frame_roles':['preserve']*13};boosts={str(f['target']):f['boost'] for f in factors};new={'columns':[0,1,2],'checks':[{}]*121,'inputs':{**prior['inputs'],'cases':cases+[guard],'retained_responses':boosts},'factors':factors,'delta_l2':1.};receipt=root/'new.json';receipt.write_text(json.dumps(new));calls=[]
            class Session:
                async def initialize(self):pass
                async def call_tool(self,name,args,**kwargs):
                    calls.append((name,args));return SimpleNamespace(isError=False,structuredContent={'recording_file':str(receipt)} if len(calls)==1 else {'file':'new.gguf','sha256':'a'*64})
            @asynccontextmanager
            async def transport(*args,**kwargs):yield(None,None)
            @asynccontextmanager
            async def client(*args,**kwargs):yield Session()
            with mock.patch.object(study,'stdio_client',transport),mock.patch.object(study,'ClientSession',client):asyncio.run(study.derive(root,{'prior_plan_file':str(path),'guard_case':guard,'retained_responses':boosts}))
            self.assertEqual(len(calls),2);args=calls[0][1];self.assertEqual(args['cases'],cases+[guard]);self.assertEqual(args['max_source_logits'],24_000_000);self.assertEqual(args['max_hard_points'],128);self.assertEqual(args['max_trace_count'],24);self.assertEqual(args['retained_responses'],boosts);self.assertNotIn('Metal',str(args['cases']));self.assertTrue(json.loads((root/'plan-results.json').read_text())['old108_hard_states_retained'])
