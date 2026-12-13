from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.eos_model import rounded_addition,budget,legacy_cohorts,export,validate


class EOSModelTests(unittest.TestCase):
    def test_add_to_serialized_parent_not_single_round_original_old_new_sum(self):
        def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
        previous_increment=3*2**-26;parent=f32(1.+previous_increment)
        actual=rounded_addition([[parent]],[previous_increment],[1.])[0,0]
        self.assertEqual(actual,1.);self.assertNotEqual(actual,f32(1.+2*previous_increment))

    def test_additive_product_is_independently_rounded_per_cell_and_bounded(self):
        actual=rounded_addition([[1.,2.],[3.,4.]],[.125,-.5],[2.,-1.])
        np.testing.assert_array_equal(actual,[[1.25,1.875],[2.,4.5]])
        with self.assertRaises(ValueError):rounded_addition([[1.]],[float('nan')],[1.])
        with self.assertRaises(ValueError):rounded_addition([[1.]],[1.,2.],[1.])

    def test_budget_reuses_known_complete_controls_and_counts_all_models_fresh(self):
        b=budget({'seen':[{}]*200},[{}]*10,[{}]*14,[{}]*44,[{}]*16)
        self.assertEqual(b,{'fixed_off_on':120,'known_candidate':400,'fresh17_four_models':80,'development_candidate':28});self.assertEqual(sum(b.values()),628)

    def test_reuse_baselines_keeps_source_incumbent_and_v97_separate_from_v104(self):
        old={'groups':{'seen':[{'name':'old'}]},'evaluation':[{'name':'fresh16'}],'baselines':{'seen':[{'task':'old','trace':'s'}]},'incumbents':{'seen':[{'task':'old','trace':'i'}]},'v97_baselines':{'seen':[{'task':'old','trace':'v'}]}}
        raw={'fresh':[{'model':m,'task':'fresh16','trace':m} for m in ('source','incumbent','v97','candidate')]}
        g,r=legacy_cohorts(old,raw);self.assertEqual(set(r),{'source','incumbent','v97'})
        for m in r:self.assertEqual(r[m]['old_fresh_v104'][0]['trace'],m)
        self.assertEqual(len(g),2)

    def test_export_attempt_refuses_a_new_candidate_even_without_model_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'protocol.json').write_text('{}');(p/'export-attempt.json').write_text('{}')
            with mock.patch('experiments.eos_model.verify'),mock.patch('experiments.eos_model.rounded_addition',side_effect=AssertionError('must not recompile')):
                with self.assertRaisesRegex(ValueError,'second'):export(p)
