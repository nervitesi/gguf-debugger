import unittest
import numpy as np
from experiments.padding_circuit_diagnostic import classify_choice,compare_prefix


class GeometryControlsTests(unittest.TestCase):
    def test_three_way_choice_and_strict_ids(self):
        self.assertEqual(classify_choice(1,1,2),'zero_matches_original_circuit_changes_choice')
        self.assertEqual(classify_choice(1,2,2),'zero_already_matches_candidate')
        self.assertEqual(classify_choice(1,3,2),'zero_third_choice')
        for ids in ((1,1,1),(True,1,2),(1,-1,2)):
            with self.assertRaises(ValueError):classify_choice(*ids)

    def test_full_prefix_bitwise_control_no_tolerance(self):
        z=np.zeros((2,151936),dtype='<f4');frames=[{'phase':'prefill','input_position':5,'input_token_id':7},{'phase':'decode','input_position':6,'input_token_id':8}]
        self.assertEqual(compare_prefix(z.tobytes(),z.tobytes(),frames,frames),2)
        changed=z.copy();changed[0,2]=np.nextafter(np.float32(0),np.float32(1))
        with self.assertRaises(ValueError):compare_prefix(changed.tobytes(),z.tobytes(),frames,frames)
        with self.assertRaises(ValueError):compare_prefix(z.tobytes()[:-4],z.tobytes(),frames,frames)

    def test_history_mismatch_and_nonfinite_vocabulary_rejected(self):
        z=np.zeros((1,151936),dtype='<f4');f=[{'phase':'prefill','input_position':5,'input_token_id':7}]
        with self.assertRaises(ValueError):compare_prefix(z.tobytes(),z.tobytes(),f,[{**f[0],'input_token_id':8}])
        z[0,-1]=np.nan
        with self.assertRaises(ValueError):compare_prefix(z.tobytes(),z.tobytes(),f,f)
