import unittest
from experiments.contrast_float_study import FRESH,oracle,stress_inputs
from experiments.audit_python_development import cpython
from gguf_debugger.python_cases import evaluate_python_cases


class ContrastCohortTests(unittest.TestCase):
    def test_all60_primary_reference_cases(self):
        count=0
        for name,args,_,ref,inputs in FRESH:
            prefix='def '+name+'('+', '.join(args)+'):\n    return';examples=[{'arguments':v,'expected':oracle(name,v)} for v in inputs]
            r=evaluate_python_cases(prefix,ref,name,args,examples);self.assertTrue(r['passed'],r);count+=len(inputs)
        self.assertEqual(count,60)

    def test_all20_large_integer_reference_cases_independently(self):
        count=0
        for name,args,_,ref,_ in FRESH:
            inputs=stress_inputs(name)
            if not inputs:continue
            examples=[{'arguments':v,'expected':oracle(name,v)} for v in inputs];code='def '+name+'('+', '.join(args)+'):\n    return'+ref
            r=cpython({'evaluation':{'status':'unsupported','extracted_code':code}},{'name':name,'arguments':args,'examples':examples});self.assertEqual(r['status'],'pass');count+=len(r['examples'])
        self.assertEqual(count,20)

    def test_signed_exact_rounding_and_closed_boundaries(self):
        for n in (-2**60-1,-23,-1,0,1,23,2**60+1):
            for d in (-7,-3,1,3,7):
                self.assertEqual(oracle('floor_then_negate',[n,d]),-(n//d))
                self.assertEqual(oracle('quotient_round_up',[n,d]),-(-n//d))
                self.assertEqual(oracle('modulo_identity',[n,d]),n%d)
                self.assertEqual(oracle('division_toward_zero',[n,d]),(abs(n)//abs(d))*(1 if (n<0)==(d<0) else -1))
        self.assertIs(oracle('inside_closed_range',[2,2,2]),True)
        self.assertEqual(oracle('positive_ceil_else_flag',[0,-3]),-13)
        with self.assertRaises(ValueError):oracle('unknown',[0])

    def test_successful_export_result_is_recorded_without_driver_NameError_or_retry(self):
        # Regression for v78's reporting failure; numerical MCP export has its
        # own real integration test in test_float_ffn_direction.
        import asyncio
        from contextlib import asynccontextmanager
        import json
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest import mock
        from experiments import contrast_float_study as study
        async def run(root):
            inputs={'cases':[{'trace_file':'source'}],'calibration_trace_files':['cal'],'calibration_strength':1000.}
            prior={'columns':[0,1],'inputs':inputs};current={**prior,'checks':[{}]*86,'delta_l2':.2,'factors':[{'response_interval':{'lower_bound':1.}}]}
            prior_file=root/'prior.json';receipt=root/'current.json';prior_file.write_text(json.dumps(prior));receipt.write_text(json.dumps(current))
            plan={'recording_file':str(receipt)};export={'file':'already-published.gguf','sha256':'a'*64};calls=[]
            class Session:
                async def initialize(self):pass
                async def call_tool(self,name,args,**kw):
                    calls.append(name);return SimpleNamespace(isError=False,structuredContent=plan if len(calls)==1 else export)
            @asynccontextmanager
            async def transport(*a,**kw):yield (None,None)
            @asynccontextmanager
            async def client(*a,**kw):yield Session()
            with mock.patch.object(study,'stdio_client',transport),mock.patch.object(study,'ClientSession',client):
                await study.plan_async(root,{'prior_plan_file':str(prior_file),'columns':[0,1]})
            saved=json.loads((root/'plan-results.json').read_text());self.assertEqual(saved['export'],export)
            self.assertEqual(calls,['model_plan_float_ffn_response','model_export_float_ffn_response'])
        with tempfile.TemporaryDirectory() as tmp:asyncio.run(run(Path(tmp)))
