import unittest
from experiments.teacher_latent_source import requests
from experiments.heldout_loop_study import costs

class TeacherLatentSourceTests(unittest.TestCase):
    def test_controls_separate_from_all_four_latent_mechanisms(self):
        t={'name':'source','prompt':'exact source'}
        control=requests(t,'controls');latent=requests(t,'latent')
        self.assertEqual([c['mode'] for c in control],['standard','capture'])
        self.assertEqual([c['mode'] for c in latent],['hidden','zero','soft','hard'])
        self.assertTrue(all(c['latent_steps']==0 for c in control))
        self.assertTrue(all(c['latent_steps']==2 and c['prompt']==t['prompt'] for c in latent))
        with self.assertRaises(ValueError):requests(t,'adaptive')
    def test_hidden_work_is_counted_even_if_only_EOG_is_visible(self):
        self.assertEqual(costs(70,60,2,1),{'latent_forward_passes':2,'forward_input_tokens':72,'decode_calls':4})
        self.assertEqual(costs(70,60,0,1),{'latent_forward_passes':0,'forward_input_tokens':70,'decode_calls':2})
