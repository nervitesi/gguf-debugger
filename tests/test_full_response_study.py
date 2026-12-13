import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from experiments import full_response_study as study
from experiments.audit_full_response import full_reference,semantic
from experiments.audit_full_response_receipt import eigen_minimum

class FullResponseStudyTests(unittest.TestCase):
    def test_fresh_references_cover84_signed_and_large_cases_and_are_new(self):
        from experiments.full_response_cohort import fresh_tasks
        from experiments.desired_edit_cohort import fresh_tasks as prior_tasks
        from gguf_debugger.python_cases import evaluate_python_cases
        new=fresh_tasks();self.assertFalse({t['prompt'] for t in new}&{t['prompt'] for t in prior_tasks()});count=0
        for t in new:
            rec={'evaluation':evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])}
            for stress,examples in ((False,t['examples']),(True,t['stress_examples'])):
                if not examples:continue
                checked=semantic(rec,t,stress);self.assertEqual(checked['status'],'pass');count+=len(checked['examples'])
        self.assertEqual(count,84)

    def test_full_reference_requires_actual_bytes_all_tokens_and_real_EOS_termination(self):
        task={'reference':' abs(n)//abs(d)'};targets=[3647,9,151645];good={'token_ids':targets,'completion_hex':task['reference'].encode().hex(),'stop_reason':'eog','completion':task['reference']}
        self.assertTrue(full_reference(good,task,targets)['passed'])
        for change in ({'token_ids':targets[:-1]},{'stop_reason':'n_predict'},{'completion_hex':(task['reference']+' # text').encode().hex()}):
            self.assertFalse(full_reference({**good,**change},task,targets)['passed'])

    def test_independent_SVD_retains_consistent_duplicate_and_refuses_conflict(self):
        x=[[1.,0.,0.],[0.,1.,0.],[1.,0.,0.]];g=np.diag([2.,3.,4.]);solution,rank=eigen_minimum(x,[2.,3.,2.],g)
        np.testing.assert_allclose(solution,[2.,3.,0.],atol=1e-12);self.assertEqual(rank,2)
        with self.assertRaisesRegex(ValueError,'Incompatible'):eigen_minimum(x,[2.,3.,2.1],g)

    def test_one_MCP_plan_preserves_every_prior_case_and_both_full_CPU_traces_with_exact_boosts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);oldcases=[{'trace_file':f'old{i}'} for i in range(21)];prior={'inputs':{'cases':oldcases,'calibration_trace_files':['cal']},'columns':[0,1],'factors':[{'target':366,'direction':[1.,0.],'boost':5.7},{'target':2651,'direction':[0.,1.],'boost':2.}]};priorfile=root/'old.json';priorfile.write_text(json.dumps(prior));fit=study.fit_cases([{'trace_file':'negativeCPU','role':'edit','target_token_ids':[366,3647,151645],'frame_roles':['edit','edit','preserve'],'name':'negative'},{'trace_file':'positiveCPU','role':'preserve','target_token_ids':[2604,151645],'frame_roles':['preserve','preserve'],'name':'positive'}]);current={'columns':[0,1],'checks':[{}]*108,'inputs':{**prior['inputs'],'cases':oldcases+fit,'retained_responses':{'366':5.7,'2651':2.}},'factors':[{'target':366,'source_token_id':961,'direction':[1.,0.],'boost':5.7},{'target':2651,'source_token_id':366,'direction':[0.,1.],'boost':2.},{'target':3647,'source_token_id':481,'direction':[1.,1.],'boost':2.33}],'delta_l2':1.};receipt=root/'new.json';receipt.write_text(json.dumps(current));calls=[]
            class Session:
                async def initialize(self):pass
                async def call_tool(self,name,args,**kwargs):
                    calls.append((name,args));return SimpleNamespace(isError=False,structuredContent={'recording_file':str(receipt)} if len(calls)==1 else {'file':'new.gguf','sha256':'a'*64})
            @asynccontextmanager
            async def transport(*args,**kwargs):yield (None,None)
            @asynccontextmanager
            async def client(*args,**kwargs):yield Session()
            p={'prior_plan_file':str(priorfile),'fit_cases':fit,'retained_responses':{'366':5.7,'2651':2.},'source_only_feasibility':{'factors':[{'target':3647,'response_to_use':2.33}]}}
            with mock.patch.object(study,'stdio_client',transport),mock.patch.object(study,'ClientSession',client):asyncio.run(study.derive(root,p))
            self.assertEqual(len(calls),2);args=calls[0][1];self.assertEqual(args['cases'],oldcases+fit);self.assertEqual((args['max_trace_count'],args['max_hard_points'],args['max_source_logits']),(24,128,20_000_000));self.assertEqual(args['retained_responses'],p['retained_responses']);self.assertNotIn('Metal',str(args['cases']));self.assertTrue(json.loads((root/'plan-results.json').read_text())['old89_hard_states_retained'])
