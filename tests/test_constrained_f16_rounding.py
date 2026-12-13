import asyncio,itertools,os,sys,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from gguf_debugger.constrained_f16_rounding import bracket,plan_rounding


def arguments():
    return {'activations':[[10.,-10.],[1.,1.]],'original_row':[0.,0.],'ideal_row':[1.000244140625]*2,'protected':[True,False],
            'base_margin':[0.,-1.0015],'native_target':[0.,0.],'native_best_other':[2.,2.],'native_winner':[0,0],'row_id':3}


class ConstrainedF16RoundingTests(unittest.TestCase):
    def test_brackets_signed_exact_subnormal_and_limits(self):
        lo,hi,near=bracket([1.0003,-1.0003,0.,-0.,2**-25,65504.,-65504.])
        v=np.array([1.0003,-1.0003,0.,-0.,2**-25,65504.,-65504.])
        self.assertTrue(np.all(lo.astype(float)<=v));self.assertTrue(np.all(hi.astype(float)>=v))
        self.assertEqual(lo[4],0);self.assertEqual(float(hi[4]),2**-24)
        self.assertEqual(near[3].view('u2'),0x8000)
        with self.assertRaises(ValueError):bracket([70000.])

    def test_two_simultaneous_flips_are_required_and_match_exhaustive_oracle(self):
        args=arguments();r=plan_rounding(**args);self.assertTrue(r['source_checks_pass']);self.assertEqual(r['rounding_flips'],2)
        lo,hi,near=bracket(args['ideal_row']);feasible=[]
        for choice in itertools.product((0,1),repeat=2):
            row=np.where(choice,hi,lo).astype(float)
            if abs(10*(row[0]-row[1]))<=.001 and row.sum()-1.0015>=1:feasible.append(row)
        self.assertEqual(len(feasible),1);self.assertEqual(r['stored_values'],feasible[0].tolist())
        self.assertFalse(r['independently_proven_global_optimal'])

    def test_infeasible_box_does_not_return_stored_values(self):
        a=arguments();a['activations']=[[1.,1.],[1.,1.]]
        r=plan_rounding(**a);self.assertFalse(r['source_checks_pass']);self.assertIsNone(r['stored_values']);self.assertEqual(r['solver_status'],2)

    def test_timeout_feasible_incumbent_is_checked_without_optimality_claim(self):
        result=SimpleNamespace(status=1,message='time limit',x=np.ones(2))
        with patch('scipy.optimize.milp',return_value=result):r=plan_rounding(**arguments())
        self.assertTrue(r['source_checks_pass']);self.assertFalse(r['solver_reported_optimal'])

    def test_fractional_or_integer_but_invalid_incumbents_are_rejected(self):
        for choices in (np.array([.5,1.]),np.zeros(2),np.array([1.,0.])):
            result=SimpleNamespace(status=1,message='time limit',x=choices)
            with patch('scipy.optimize.milp',return_value=result):r=plan_rounding(**arguments())
            self.assertFalse(r['source_checks_pass']);self.assertIsNone(r['stored_values'])

    def test_validation_prevents_solve_for_invalid_inputs(self):
        for key,value in [('original_row',[.1,0.]),('protected',[1,0]),('native_winner',[True,0]),('ideal_row',[float('nan'),1.]),('activations',[[1.],[2.]])]:
            a=arguments();a[key]=value
            with patch('scipy.optimize.milp') as solve,self.assertRaises(ValueError):plan_rounding(**a)
            solve.assert_not_called()

    def test_actual_standalone_MCP_returns_checked_two_flip_plan(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.constrained_f16_rounding'],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();reply=await s.call_tool('model_plan_constrained_f16_rounding',arguments())
                    self.assertFalse(reply.isError);self.assertTrue(reply.structuredContent['source_checks_pass']);self.assertEqual(reply.structuredContent['rounding_flips'],2)
        with self.assertNoLogs('mcp.client.stdio',level='ERROR'):
            asyncio.run(run())
