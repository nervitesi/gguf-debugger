import asyncio,os,sys,unittest
from gguf_debugger.constrained_f16_rounding_receipt import requested_options,recover_options


class RoundingReceiptTests(unittest.TestCase):
    def test_recovery_changes_only_options_without_mutating_original(self):
        partial={'time_limit':30.,'mip_rel_gap':0.,'presolve':True};original={'options':partial,'stored_values':[1.,2.]}
        result=recover_options(original)
        self.assertEqual(original,{'options':partial,'stored_values':[1.,2.]})
        self.assertEqual(result['options'],requested_options());self.assertEqual(result['stored_values'],original['stored_values'])
        with self.assertRaises(ValueError):recover_options({'options':{'time_limit':300.}})

    def test_actual_preferred_MCP_reports_full_options_and_quiet_wire(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.constrained_f16_rounding_receipt'],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'})
            args={'activations':[[10.,-10.],[1.,1.]],'original_row':[0.,0.],'ideal_row':[1.000244140625]*2,'protected':[True,False],'base_margin':[0.,-1.0015],'native_target':[0.,0.],'native_best_other':[2.,2.],'native_winner':[0,0],'row_id':3}
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();r=await s.call_tool('model_plan_constrained_f16_rounding',args)
                    self.assertFalse(r.isError);self.assertTrue(r.structuredContent['source_checks_pass']);self.assertEqual(r.structuredContent['options'],requested_options())
        with self.assertNoLogs('mcp.client.stdio',level='ERROR'):asyncio.run(run())
