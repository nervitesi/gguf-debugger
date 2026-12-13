import asyncio,inspect,os,sys,unittest
from gguf_debugger import constrained_f16_rounding as original
from gguf_debugger.constrained_f16_rounding_guarded import plan_rounding,STORED_DRIFT_CAP

class GuardedRoundingTests(unittest.TestCase):
    def args(self,scale=1.):
        return {'activations':[[scale,0.],[0.,1.]],'original_row':[1.,0.],'ideal_row':[.9995,1.1],
          'protected':[True,False],'base_margin':[scale,0.],'native_target':[scale,0.],'native_best_other':[0.,0.],'native_winner':[7,0],'row_id':7}
    def test_small_guard_plan_passes_and_options_receipt_is_complete(self):
        r=plan_rounding(**self.args());self.assertTrue(r['source_checks_pass'])
        self.assertLessEqual(r['protected_drift_max_abs'],STORED_DRIFT_CAP)
        self.assertEqual(r['options'],{'time_limit':30.,'node_limit':2000,'mip_rel_gap':0.,'presolve':True,'disp':False})
        self.assertTrue(r['numerical_method_changed']);self.assertEqual(r['mandatory_native_drift_cap'],.001)
        self.assertFalse(r['native_response_proven'])
    def test_old_cap_feasible_but_stricter_guard_can_reject_without_relaxation(self):
        args=self.args(2.04);old=original.plan_rounding(**args);new=plan_rounding(**args)
        self.assertTrue(old['source_checks_pass']);self.assertGreater(old['protected_drift_max_abs'],.00099)
        self.assertFalse(new['source_checks_pass']);self.assertIsNone(new['stored_values'])
    def test_original_namespace_source_and_code_are_not_modified(self):
        code=original.plan_rounding.__code__;source=inspect.getsource(original.plan_rounding)
        plan_rounding(**self.args())
        self.assertIs(original.plan_rounding.__code__,code);self.assertEqual(inspect.getsource(original.plan_rounding),source)
        self.assertFalse(hasattr(original,'_STORED_CAP'));self.assertIn('lower=np.where(mask,-.001',source)
    def test_actual_MCP_exposes_strict_guard_and_rejects_boolean_numeric_input(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.constrained_f16_rounding_guarded'],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();self.assertEqual([t.name for t in (await s.list_tools()).tools],['model_plan_guarded_f16_rounding'])
                    r=await s.call_tool('model_plan_guarded_f16_rounding',self.args());self.assertFalse(r.isError);self.assertTrue(r.structuredContent['source_checks_pass'])
                    r=await s.call_tool('model_plan_guarded_f16_rounding',{**self.args(),'row_id':True});self.assertTrue(r.isError)
        asyncio.run(run())
