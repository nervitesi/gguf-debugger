from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.eos_response_preflight import geometry,labels_for,product_error,run


class EOSResponsePreflightTests(unittest.TestCase):
    def test_full_answer_including_eos_and_prefix_states_have_correct_roles(self):
        magnitude=labels_for('magnitude_edit_trajectory',3);healthy=labels_for('healthy_complete_trajectory',4)
        self.assertEqual(magnitude,[0.,0.,1.]);self.assertEqual(healthy,[0.]*4)
        all_labels=[0.]*121+magnitude*8+healthy*8
        self.assertEqual(len(all_labels),177);self.assertEqual(sum(all_labels),8)
        for role,count in (('healthy_complete_trajectory',1),('magnitude_edit_trajectory',2),('other',4)):
            with self.assertRaises(ValueError):labels_for(role,count)

    def test_geometry_retains_compatible_duplicates_and_flags_conflicting_labels_without_solving(self):
        a=[[1.,0.,0.],[1.,0.,0.],[0.,1.,0.]]
        r=geometry(a,[0.,0.,1.]);self.assertEqual(r['rank'],2);self.assertEqual(r['nullity'],1)
        self.assertTrue(r['compatible_at_1e_6']);self.assertFalse(r['new_weights_derived'])
        self.assertFalse(geometry(a,[0.,1.,1.])['compatible_at_1e_6'])
        with self.assertRaises(ValueError):geometry(a,[0.,1.])

    def test_batched_numerics_reference_global_vector_index_not_output_tensor_slice(self):
        expected=[[1.,2.],[3.,4.],[5.,6.]];batches=[(0,expected[:2],{}),(2,expected[2:],{})]
        with mock.patch('experiments.eos_response_preflight._batches',return_value=iter(batches)):
            self.assertEqual(product_error('unused',{},[0,1,2],expected),0.)
        with mock.patch('experiments.eos_response_preflight._batches',return_value=iter([(0,expected[:2],{}),(2,[[5.,6.1]],{})])):
            with self.assertRaises(ValueError):product_error('unused',{},[0,1,2],expected)
        with mock.patch('experiments.eos_response_preflight._batches',return_value=iter([(0,expected[:2],{})])):
            with self.assertRaises(ValueError):product_error('unused',{},[0,1,2],expected)

    def test_invalid_or_missing_product_frames_and_nonfinite_values_rejected(self):
        for batch in [(1,[[0.]],{}),(0,[[float('nan')]],{}),(0,[[0.,1.]],{})]:
            with mock.patch('experiments.eos_response_preflight._batches',return_value=iter([batch])):
                with self.assertRaises(ValueError):product_error('unused',{},[0],[[0.]])

    def test_attempt_or_results_prevent_native_restart(self):
        for name in ('attempt.json','results.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/name).write_text('{}')
                with mock.patch('experiments.eos_response_preflight.verify'),mock.patch('experiments.eos_response_preflight.native',side_effect=AssertionError('must not infer')):
                    with self.assertRaisesRegex(ValueError,'restart'):run(p)
