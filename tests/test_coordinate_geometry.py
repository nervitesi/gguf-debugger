import unittest
from unittest import mock
import json
from pathlib import Path
import tempfile
import numpy as np
from experiments.coordinate_geometry import analyse, row_balanced_pivots


class CoordinateGeometryTests(unittest.TestCase):
    def data(self):
        return [[1.,1.,0.,0.,0.,0.],[0.,0.,2.,0.,0.,0.],[0.,0.,0.,3.,0.,0.],[1.,1.,0.,0.,0.,0.]], [[1.,1.,1.,1.,1.,1.]], [0,2,3]

    def test_duplicate_rows_kept_full_rank_captured_and_deterministic_ties(self):
        x,c,cols=self.data();r=analyse(x,c,cols,budget=3)
        self.assertEqual(r['hard_rows'],4);self.assertEqual(r['full_source_raw']['rank'],3)
        self.assertIn(0,r['pivots_in_order']);self.assertNotIn(1,r['pivots_in_order'])
        self.assertEqual(r['profiles']['qr_hybrid']['columns'],[0,2,3])
        self.assertTrue(r['profiles']['qr_hybrid']['full_source_balanced_rank_retained'])
        self.assertFalse(r['new_response_vectors_derived']);self.assertFalse(r['desired_responses_used_for_selection'])
        self.assertEqual(r,analyse(x,c,cols,budget=3))

    def test_row_balancing_is_scale_invariant_and_zero_rows_are_retained(self):
        x,c,cols=self.data();p,_,_=row_balanced_pivots(x,3)
        scaled=np.asarray(x)*np.asarray([8.,.5,2.,8.])[:,None]
        self.assertEqual(p,row_balanced_pivots(scaled,3)[0])
        r=analyse(x+[[0.]*6],c,cols,budget=3);self.assertEqual(r['hard_rows'],5);self.assertEqual(r['zero_hard_rows'],1)
        self.assertIsNone(r['profiles']['qr_hybrid']['source_activation_energy_fractions'][-1])

    def test_insufficient_budget_nonfinite_and_foreign_shapes_are_refused(self):
        x,c,cols=self.data()
        with self.assertRaisesRegex(ValueError,'full balanced'):row_balanced_pivots(x,2)
        for bad in ([[float('nan')]*6], [[1e7]*6], []):
            with self.assertRaises(ValueError):analyse(bad,c,cols,budget=3)
        with self.assertRaisesRegex(ValueError,'widths'):analyse(x,[[1.]*5],cols,budget=3)
        with self.assertRaises(ValueError):analyse(x,c,[0,0,2],budget=3)

    def test_metric_whitened_spectrum_agrees_with_independent_Cholesky_without_any_weight_solver(self):
        x,c,cols=self.data()
        with mock.patch('gguf_debugger.metric_response.solve_metric_response',side_effect=AssertionError('no fit')):
            r=analyse(x,c,cols,budget=3)
        selected=np.asarray(x)[:,cols];cal=np.asarray(c)[:,cols];cal/=np.linalg.norm(cal,axis=1)[:,None]
        g=np.eye(3)+1000.*cal.T@cal/len(cal);white=np.linalg.solve(np.linalg.cholesky(g),selected.T).T
        singular=np.linalg.svd(white,compute_uv=False)
        self.assertAlmostEqual(r['profiles']['current']['metric_whitened']['retained_condition_number'],singular[0]/singular[2],places=9)

    def test_attempt_marker_refuses_restart_before_loading_any_source_activation(self):
        from experiments import coordinate_geometry_study as study
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'protocol.json').write_text('{}');(root/'attempt.json').write_text('{}')
            with mock.patch.object(study,'verify'),mock.patch.object(study,'trace') as trace:
                with self.assertRaisesRegex(ValueError,'restart'):study.run(root)
            trace.assert_not_called()
