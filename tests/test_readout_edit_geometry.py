import asyncio
import math
import os
import sys
import unittest

from gguf_debugger.readout_edit_geometry import analyze_readout_edit_geometry as analyze


class ReadoutEditGeometryTests(unittest.TestCase):
    def test_analytic_orthogonal_direction_and_signed_shifts(self):
        r=analyze([[1.,0.]], [[2.,3.],[2.,3.]], [6.,-6.], 2.)
        self.assertEqual(r['protected_rank'],1)
        for x in r['independent_edits']:
            self.assertEqual(x['outside_retained_protected_span_l2'],3.)
            self.assertEqual(x['necessary_norm_bound_exact_zero_protection'],2.)
            self.assertEqual(x['checked_direction_protected_drift_max_abs'],0.)
            self.assertTrue(x['independent_fixed_activation_direction_passes'])
            self.assertEqual(x['checked_direction_achieved_shift'],x['requested_logit_shift'])

    def test_duplicate_scaled_zero_rows_do_not_create_available_direction(self):
        r=analyze([[1.,1.],[2.,2.],[0.,0.]],[[3.,3.],[3.,3.]], [1.,0.],10.)
        self.assertEqual(r['protected_rank'],1)
        self.assertEqual(r['zero_protected_rows'],1)
        self.assertFalse(r['independent_edits'][0]['independent_fixed_activation_direction_passes'])
        self.assertTrue(r['independent_edits'][1]['independent_fixed_activation_direction_passes'])

    def test_tiny_available_direction_exposes_large_norm(self):
        r=analyze([[1.,0.]],[[1.,1e-9]],[1.],10.)['independent_edits'][0]
        self.assertAlmostEqual(r['independent_direction_delta_l2'],1e9,places=5)
        self.assertFalse(r['independent_direction_within_norm_budget'])

    def test_truncated_singular_direction_does_not_silently_certify_protection(self):
        r=analyze([[1.,0.],[1.,1e-8]],[[0.,1.]],[1e6],1e6)
        self.assertEqual(r['protected_rank'],1)
        x=r['independent_edits'][0]
        self.assertGreater(x['checked_direction_protected_drift_max_abs'],.001)
        self.assertFalse(x['independent_fixed_activation_direction_passes'])

    def test_individually_feasible_conflicting_edits_are_not_joint_certificate(self):
        r=analyze([[1.,0.]],[[0.,1.],[0.,1.]],[1.,-1.],10.)
        self.assertTrue(all(x['independent_fixed_activation_direction_passes'] for x in r['independent_edits']))
        self.assertFalse(r['joint_feasibility_proven'])
        self.assertFalse(r['stored_dtype_feasibility_proven'])

    def test_analytic_non_axis_basis_and_zero_protection(self):
        r=analyze([[1.,1.,0.]],[[1.,-1.,1.]],[3.],2.)['independent_edits'][0]
        self.assertAlmostEqual(r['independent_direction_delta_l2'],math.sqrt(3))
        self.assertLess(r['checked_direction_protected_drift_max_abs'],1e-12)
        z=analyze([[0.,0.]],[[3.,4.]],[10.],2.)
        self.assertEqual(z['protected_rank'],0)
        self.assertEqual(z['independent_edits'][0]['independent_direction_delta_l2'],2.)

    def test_invalid_shapes_types_nonfinite_and_budgets(self):
        for H,E,b,B in [([],[[1.]],[1.],1.), ([[1.]],[[1.,2.]],[1.],1.),
                          ([[True]],[[1.]],[1.],1.), ([[float('nan')]],[[1.]],[1.],1.),
                          ([[1.]],[[1.]],[float('inf')],1.), ([[1.]],[[1.]],[1.],True),
                          ([[1.]],[[1.]],[],1.), ([[1.]],[[1.]],[1.],0.)]:
            with self.subTest(H=H,E=E,b=b,B=B),self.assertRaises(ValueError):analyze(H,E,b,B)

    def test_actual_mcp_tool_roundtrip_and_repeat(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.readout_edit_geometry'],env=env)
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize()
                    names=[t.name for t in (await s.list_tools()).tools]
                    self.assertIn('model_analyze_readout_edit_geometry',names)
                    args={'protected_activations':[[1.,0.]],'edit_activations':[[0.,1.]],'requested_logit_shifts':[2.],'maximum_delta_l2':2.}
                    a=await s.call_tool('model_analyze_readout_edit_geometry',args)
                    b=await s.call_tool('model_analyze_readout_edit_geometry',args)
                    self.assertFalse(a.isError);self.assertFalse(b.isError)
                    self.assertEqual(a.structuredContent,b.structuredContent)
                    self.assertTrue(a.structuredContent['independent_edits'][0]['independent_fixed_activation_direction_passes'])
        asyncio.run(run())
