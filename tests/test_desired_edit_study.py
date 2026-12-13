import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from experiments import desired_edit_study as study


class DesiredEditStudyTests(unittest.TestCase):
    def test_new_lower_id_factor_and_validation_metal_do_not_replace_old_target_or_enter_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old_inputs={'cases':[{'trace_file':f'old{i}'} for i in range(20)],'calibration_trace_files':['cal'],'calibration_strength':1000.};old={'inputs':old_inputs,'columns':[0,1],'factors':[{'target':2651,'direction':[1.,0.],'boost':2.}]};prior=root/'old.json';prior.write_text(json.dumps(old))
            cpu={'trace_file':'newCPU','role':'edit','target_token_ids':[366],'frame_roles':['edit']};current={**old,'inputs':{**old_inputs,'cases':old_inputs['cases']+[cpu]},'checks':[{}]*89,'delta_l2':.3,'factors':[{'target':366,'source_token_id':961,'direction':[0.,1.],'boost':5.},{'target':2651,'direction':[1.,0.],'boost':2.}]};receipt=root/'new.json';receipt.write_text(json.dumps(current));calls=[]
            class Session:
                async def initialize(self):pass
                async def call_tool(self,name,args,**kwargs):
                    calls.append((name,args));return SimpleNamespace(isError=False,structuredContent={'recording_file':str(receipt)} if len(calls)==1 else {'file':'model.gguf','sha256':'a'*64})
            @asynccontextmanager
            async def transport(*args,**kwargs):yield (None,None)
            @asynccontextmanager
            async def client(*args,**kwargs):yield Session()
            p={'prior_plan_file':str(prior),'fit_case':cpu,'source_only_feasibility':{'factors':[{'target':366,'selected_response':5.}]}}
            with mock.patch.object(study,'stdio_client',transport),mock.patch.object(study,'ClientSession',client):asyncio.run(study.derive(root,p))
            self.assertEqual(calls[0][1]['cases'],old_inputs['cases']+[cpu]);self.assertEqual(calls[0][1]['max_trace_count'],21);self.assertNotIn('Metal',str(calls[0][1]['cases']))
            saved=json.loads((root/'plan-results.json').read_text());self.assertTrue(saved['old88_hard_states_retained']);self.assertTrue(saved['only_CPU_new_state_fitted']);self.assertEqual(len(calls),2)

    def test_preregistered_independent_audit_covers_fresh_references_shift_and_safe_stress(self):
        from experiments.desired_edit_cohort import fresh_tasks
        from experiments.audit_desired_edit import semantic
        from gguf_debugger.python_cases import evaluate_python_cases
        count=0
        for task in fresh_tasks():
            evaluation=evaluate_python_cases(task['prefix'],task['reference'],task['name'],task['arguments'],task['examples']);rec={'evaluation':evaluation}
            self.assertEqual(semantic(rec,task,False)['status'],'pass');count+=len(task['examples'])
            if task['stress_examples']:
                result=semantic(rec,task,True);self.assertEqual(result['status'],'pass');count+=len(result['examples'])
        self.assertEqual(count,84)
        task={'name':'rotate_left_8','arguments':['value','shift'],'examples':[{'arguments':[129,1],'expected':3},{'arguments':[129,0],'expected':129}],'stress_examples':[]}
        ev=evaluate_python_cases('def rotate_left_8(value,shift):\n    return',' (value << shift) & 255',task['name'],task['arguments'],task['examples'])
        self.assertEqual([v['passed'] for v in semantic({'evaluation':ev},task,False)['examples']],[False,True])
        unsafe={'name':'unsafe','arguments':['n'],'stress_examples':[{'arguments':[2**90],'expected':0}]}
        rec={'evaluation':{'status':'unsupported','extracted_code':'def unsafe(n):\n return [n] * n'}}
        self.assertEqual(semantic(rec,unsafe,True)['status'],'uncovered_by_independent_subset')
