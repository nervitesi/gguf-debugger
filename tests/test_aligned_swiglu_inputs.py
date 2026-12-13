import inspect
from pathlib import Path
import unittest
from unittest.mock import patch
from experiments import swiglu_input_geometry as original
from experiments import audit_swiglu_input_geometry as auditor
from experiments.aligned_swiglu_inputs import transformed_source,native_or_reuse,COUNTERS


class AlignedSwiGLUInputsTests(unittest.TestCase):
    def test_only_dimensions_and_counter_names_change_in_frozen_run(self):
        restored=transformed_source(original.run).replace('5120','4896').replace("'parent_trajectories_verified'","'new_native_calls'")
        self.assertEqual(restored,inspect.getsource(original.run))

    def test_original_audit_math_is_unchanged(self):
        changed="'actual_parent_trajectories_checked':56,'new_native_parent_captures':54,'reused_aligned_probe_captures':2"
        restored=transformed_source(auditor.audit).replace(changed,"'new_native_parent_captures':56").replace('5119','4895').replace('5120','4896').replace("'parent_trajectories_verified'","'new_native_calls'")
        self.assertEqual(restored,inspect.getsource(auditor.audit))

    def test_non_reused_native_call_delegates_and_tracks_attempt_completion(self):
        args=(Path('/new'),'parent-on-1','model','prompt','CPU',0,[10],True,['filter'])
        COUNTERS.clear();COUNTERS.update(attempted=0,completed=0,reused=0)
        with patch('experiments.aligned_swiglu_inputs.read',return_value={'reused_capture_paths':{}}),patch('experiments.aligned_swiglu_inputs.save'),patch.object(original,'native',return_value='actual') as native:
            self.assertEqual(native_or_reuse(*args),'actual');native.assert_called_once_with(*args)
        self.assertEqual(COUNTERS,{'attempted':1,'completed':1,'reused':0})

    def test_failed_native_call_cannot_be_counted_completed(self):
        COUNTERS.clear();COUNTERS.update(attempted=0,completed=0,reused=0)
        with patch('experiments.aligned_swiglu_inputs.read',return_value={'reused_capture_paths':{}}),patch('experiments.aligned_swiglu_inputs.save'),patch.object(original,'native',side_effect=ValueError('failed')):
            with self.assertRaises(ValueError):native_or_reuse(Path('/new'),'parent-on-1','m','p','CPU',0,[],True,[])
        self.assertEqual(COUNTERS,{'attempted':1,'completed':0,'reused':0})


if __name__=='__main__':unittest.main()
