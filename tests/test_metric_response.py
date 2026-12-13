import math
import unittest
from gguf_debugger.metric_response import solve_metric_response


class MetricResponseTests(unittest.TestCase):
    def test_closed_form_known_optimum_and_preservation(self):
        s,g=solve_metric_response([[1.,0.]],[1.],[[1.,1.]],100.)
        self.assertAlmostEqual(s[0],1.)
        self.assertAlmostEqual(s[1],-50/51)
        self.assertLess(g['objective'],g['baseline_objective'])
        self.assertLess(g['calibration_response_rms'],g['baseline_calibration_response_rms'])

    def test_zero_strength_reproduces_euclidean_solution(self):
        s,g=solve_metric_response([[1.,1.]],[2.],[[1.,0.]],0.)
        self.assertAlmostEqual(s[0],1.);self.assertAlmostEqual(s[1],1.)
        self.assertAlmostEqual(g['objective'],g['baseline_objective'])

    def test_full_rank_unique_solution_cannot_change(self):
        s,g=solve_metric_response([[1.,0.],[0.,1.]],[1.,2.],[[1.,1.]])
        self.assertAlmostEqual(s[0],1.);self.assertAlmostEqual(s[1],2.)
        self.assertLessEqual(g['equality_residual_max_abs'],1e-6)

    def test_row_scale_and_sign_leave_metric_unchanged(self):
        a,_=solve_metric_response([[1.,0.]],[1.],[[1.,2.]])
        b,_=solve_metric_response([[1.,0.]],[1.],[[-100.,-200.]])
        for x,y in zip(a,b):self.assertAlmostEqual(x,y)

    def test_incompatible_equalities_and_bounded_inputs_rejected(self):
        with self.assertRaises(ValueError):solve_metric_response([[1.,0.],[1.,0.]],[1.,2.],[[0.,1.]])
        for c,strength in [([[0.,0.]],1.),([[float('nan'),0.]],1.),([[1.,0.]],1001.),([[1.,0.]],True),([[1.,0.]]*17,1.)]:
            with self.assertRaises(ValueError):solve_metric_response([[1.,0.]],[1.],c,strength)
        with self.assertRaises(ValueError):solve_metric_response([[1.]*129],[1.],[[1.]*129])

    def test_actual_mcp_metric_solution(self):
        import asyncio
        import os
        from pathlib import Path
        import sys
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            root=Path(__file__).resolve().parents[1]
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(root),'--work',str(root/'traces/metric-response-tests/research-v1/mcp')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    r=await session.call_tool('activation_solve_metric_response',{'vectors':[[1.,0.]],'responses':[1.],'calibration_vectors':[[1.,1.]],'strength':100.})
                    self.assertFalse(r.isError,r.content)
                    self.assertAlmostEqual(r.structuredContent['solution'][1],-50/51)
                    self.assertFalse(r.structuredContent['geometry']['training_applied'])
        asyncio.run(run())

    def test_68_semantic_points_require_explicit_capacity(self):
        vectors=[[float(i==j) for j in range(72)] for i in range(68)];responses=[float(i+1) for i in range(68)];calibration=[[1.]*72]
        with self.assertRaises(ValueError):solve_metric_response(vectors,responses,calibration)
        s,g=solve_metric_response(vectors,responses,calibration,max_constraints=72)
        self.assertEqual(g['joint_constraint_count'],68)
        for actual,want in zip(s,responses):self.assertAlmostEqual(actual,want)
        with self.assertRaises(ValueError):solve_metric_response(vectors,responses,calibration,max_constraints=97)

    def test_prefix_correction_can_opt_into_82_equalities_without_changing_defaults(self):
        vectors=[[float(i==j) for j in range(96)] for i in range(82)];responses=[float((i%7)+1) for i in range(82)];calibration=[[1.]*96]
        for capacity in (64,72):
            with self.assertRaises(ValueError):solve_metric_response(vectors,responses,calibration,max_constraints=capacity)
        s,g=solve_metric_response(vectors,responses,calibration,max_constraints=96)
        self.assertEqual(g['joint_constraint_count'],82)
        for actual,want in zip(s,responses):self.assertAlmostEqual(actual,want)
