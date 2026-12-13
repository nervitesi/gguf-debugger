import unittest
from experiments.multiprompt_source_capture import role_labels

class MultiPromptSourceRoleTests(unittest.TestCase):
    def test_already_correct_ceil_is_protected_including_final_authored_state(self):
        self.assertEqual(role_labels('ceil',[10,11]),[-1,-1,-1])
    def test_trunc_targets_full_authored_path_and_EOS_without_replaying_EOS(self):
        self.assertEqual(role_labels('trunc',[10,11]),[10,11,151645])
        with self.assertRaises(ValueError):role_labels('trunc',[10,151645])
    def test_unrelated_or_invented_source_role_cannot_be_selected(self):
        with self.assertRaises(ValueError):role_labels('heldout',[10])
