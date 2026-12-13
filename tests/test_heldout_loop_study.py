import unittest
from experiments.heldout_loop_study import costs,CONDITIONS


class HeldoutLoopCostTests(unittest.TestCase):
    def test_latent_and_suffix_decode_work_is_not_hidden_by_visible_token_counts(self):
        base=costs(76,55,0,10);loop=costs(76,55,2,10)
        self.assertEqual(base['forward_input_tokens'],85);self.assertEqual(loop['forward_input_tokens'],87)
        self.assertEqual(base['decode_calls'],11);self.assertEqual(loop['decode_calls'],13)

    def test_discrete_and_soft_are_equal_step_controls_with_explicit_names(self):
        self.assertEqual(CONDITIONS,[('standard0','standard',0),('capture0','capture',0),('zero2','zero',2),('soft2','soft',2),('hard2','hard',2)])

    def test_single_EOG_still_counts_prompt_and_latent_forwards(self):
        self.assertEqual(costs(76,55,2,1),{'latent_forward_passes':2,'forward_input_tokens':78,'decode_calls':4})
        with self.assertRaises(ValueError):costs(76,77,2,1)
