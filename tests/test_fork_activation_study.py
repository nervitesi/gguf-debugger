import unittest
from experiments.fork_activation_study import replay_spec


class ForkActivationStudyTests(unittest.TestCase):
    def case(self, before, after, stop='eog'):
        return {'record': {'token_ids': after, 'baselines': {'v97': {'token_ids': before, 'stop_reason': stop}}}}

    def test_replay_stops_at_incoming_prefix_not_the_fork_choice(self):
        r = replay_spec(self.case([10,20,30], [10,21,90]), {'first_fork_frame':1})
        self.assertEqual(r, {'frame_index':1, 'replay_token_ids':[10], 'token_a':20, 'token_b':21, 'frames':2})

    def test_identical_control_uses_its_final_eog(self):
        r = replay_spec(self.case([10,151645], [10,151645]), {'first_fork_frame':None})
        self.assertEqual(r['replay_token_ids'], [10]); self.assertEqual((r['token_a'],r['token_b']), (421,151645))

    def test_prefill_fork_needs_no_replay(self):
        r = replay_spec(self.case([10], [20]), {'first_fork_frame':0})
        self.assertEqual(r['replay_token_ids'], []); self.assertEqual(r['frames'], 1)

    def test_rejects_different_incoming_prefix_and_same_choice(self):
        for before, after, frame in [([10,20], [11,21], 1), ([10], [10], 0)]:
            with self.assertRaises(ValueError): replay_spec(self.case(before,after), {'first_fork_frame':frame})

    def test_rejects_unfinished_or_nonidentical_control(self):
        for case in [self.case([10,20], [10,21]), self.case([10,20], [10,20], 'limit')]:
            with self.assertRaises(ValueError): replay_spec(case, {'first_fork_frame':None})

    def test_exactly_sixteen_frames_allowed_never_truncate(self):
        before = list(range(16)); after = before[:-1]+[90]
        self.assertEqual(replay_spec(self.case(before,after), {'first_fork_frame':15})['frames'], 16)
        with self.assertRaises(ValueError): replay_spec(self.case(list(range(17)),list(range(16))+[90]), {'first_fork_frame':16})


if __name__ == '__main__': unittest.main()
