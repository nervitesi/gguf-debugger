import asyncio,os,sys,unittest
from gguf_debugger.joint_readout_response import solve_joint_readout_response as solve

class JointReadoutResponseTests(unittest.TestCase):
    def test_shared_multicolumn_signed_solution_and_zero_column(self):
        r=solve([[1.,0.,0.],[0.,1.,0.],[1.,1.,2.]],[[0.,0.,0.],[0.,0.,0.],[2.,-4.,0.]],[True,True,False],[3,8,19])
        self.assertTrue(r['source_checks_pass']);self.assertEqual(r['factorizations'],1);self.assertEqual(r['rank'],3)
        for row,expected in zip(r['delta_rows_f64'],(1.,-2.,0.)):
            self.assertAlmostEqual(row['values'][0],0.);self.assertAlmostEqual(row['values'][1],0.);self.assertAlmostEqual(row['values'][2],expected)
        self.assertFalse(r['stored_dtype_feasibility_proven']);self.assertFalse(r['native_response_proven'])
    def test_conflicting_duplicate_role_never_drops_protection_or_returns_weights(self):
        r=solve([[1.,0.],[1.,0.]],[[0.],[1.]],[True,False],[7])
        self.assertFalse(r['source_checks_pass']);self.assertIsNone(r['delta_rows_f64'])
        self.assertEqual(r['source_roles'],2);self.assertGreater(r['source_response_residual_max_abs'],.49)
    def test_exact_duplicates_retained_and_norm_cap_rejects_fitting_response(self):
        r=solve([[1.,0.],[0.,1.],[0.,1.]],[[0.],[2.],[2.]],[True,False,False],[7],1.)
        self.assertFalse(r['source_checks_pass']);self.assertFalse(r['checks']['every_row_delta_norm'])
        self.assertLess(r['source_response_residual_max_abs'],1e-6);self.assertIsNone(r['delta_rows_f64']);self.assertEqual(r['edit_roles'],2)
    def test_truncated_small_singular_direction_is_not_accepted_if_target_unmet(self):
        r=solve([[1.,0.],[0.,1e-8]],[[0.],[1.]],[True,False],[7],1e6)
        self.assertEqual(r['rank'],1);self.assertFalse(r['source_checks_pass']);self.assertIsNone(r['delta_rows_f64'])
    def test_invalid_roles_ragged_nonfinite_complex_boolean_and_order_rejected(self):
        valid=([[1.,0.],[0.,1.]],[[0.],[1.]],[True,False],[7])
        bad=[([[1.,0.],[True,1.]],*valid[1:]),(valid[0],[[1.],[1.]],*valid[2:]),(valid[0],valid[1],[True,True],valid[3]),
             (valid[0],valid[1],[1,False],valid[3]),(valid[0],[[0.],[float('nan')]],*valid[2:]),(valid[0],[[0.],[1j]],*valid[2:]),
             ([[1.],[0.,1.]],*valid[1:]),(valid[0],[[0.,0.],[1.,1.]],valid[2],[8,7]),(valid[0],valid[1],valid[2],[True])]
        for args in bad:
            with self.subTest(args=args),self.assertRaises(ValueError):solve(*args)
        for cap in (True,0,float('inf')):
            with self.assertRaises(ValueError):solve(*valid,cap)
    def test_zero_rhs_returns_exact_zero_without_inventing_effects(self):
        r=solve([[1.,0.],[1.,0.]],[[0.],[0.]],[True,False],[7])
        self.assertTrue(r['source_checks_pass']);self.assertEqual(r['delta_rows_f64'][0]['values'],[0.,0.])
    def test_tiny_scale_does_not_overflow_norm_or_emit_nonfinite_JSON(self):
        import json
        r=solve([[0.,0.],[0.,1e-200]],[[0.],[1.]],[True,False],[7],1e6)
        self.assertFalse(r['source_checks_pass']);self.assertIsNone(r['delta_rows_f64'])
        self.assertAlmostEqual(r['row_diagnostics'][0]['delta_l2']/1e200,1.)
        json.dumps(r,allow_nan=False)

    def test_actual_MCP_joint_success_and_rejected_conflict(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.joint_readout_response'],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();self.assertEqual([t.name for t in (await s.list_tools()).tools],['model_solve_joint_readout_response'])
                    args={'activations':[[1.,0.],[0.,1.]],'requested_responses':[[0.],[2.]],'protected':[True,False],'row_ids':[7]}
                    x=await s.call_tool('model_solve_joint_readout_response',args);self.assertFalse(x.isError);self.assertTrue(x.structuredContent['source_checks_pass'])
                    y=await s.call_tool('model_solve_joint_readout_response',{**args,'activations':[[1.,0.],[1.,0.]]})
                    self.assertFalse(y.isError);self.assertFalse(y.structuredContent['source_checks_pass']);self.assertIsNone(y.structuredContent['delta_rows_f64'])
                    z=await s.call_tool('model_solve_joint_readout_response',{**args,'protected':[True,True]});self.assertTrue(z.isError)
                    for bad in ({'protected':[1,False]},{'row_ids':[True]},{'activations':[[True,0.],[0.,1.]]}):
                        reply=await s.call_tool('model_solve_joint_readout_response',{**args,**bad});self.assertTrue(reply.isError)
        asyncio.run(run())
