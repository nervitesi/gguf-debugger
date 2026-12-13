from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from experiments.guard_witness_study import ROOT,read,metrics,classify,choose_cases,run


class GuardWitnessStudyTests(unittest.TestCase):
    def test_full_row_margin_rank_and_ties_match_actual_argmax(self):
        m=metrics([1.,3.,2.],1)
        self.assertTrue(m['correct']);self.assertEqual(m['strongest_other'],2);self.assertEqual(m['desired_minus_best_other'],1.)
        m=metrics([1.,3.,2.],2);self.assertFalse(m['correct']);self.assertEqual(m['strict_rank'],2);self.assertEqual(m['desired_minus_best_other'],-1.)
        m=metrics([3.,3.,2.],1);self.assertFalse(m['correct']);self.assertEqual(m['strict_rank'],1);self.assertEqual(m['other_tokens_tied_with_target'],1)
        self.assertTrue(metrics([3.,3.,2.],0)['correct'])

    def test_error_witness_does_not_claim_zeroing_is_necessary(self):
        source=metrics([3.,1.],0);old_ok=metrics([2.,1.],0);old_bad=metrics([1.,2.],0)
        a=classify(source,old_ok,source);self.assertTrue(a['v97_already_correct_without_zero_guard']);self.assertFalse(a['zeroing_required_by_observed_argmax'])
        a=classify(source,old_bad,source);self.assertTrue(a['v104_repaired_wrong_next_token']);self.assertIsNone(a['zeroing_required_by_observed_argmax'])
        self.assertTrue(classify(source,old_ok,old_bad)['v104_lost_already_correct_next_token'])
        with self.assertRaises(ValueError):classify(old_bad,old_ok,source)
        with self.assertRaises(ValueError):classify(source,metrics([1.,2.],1),source)

    def test_nonfinite_shape_bool_and_out_of_range_rejected(self):
        for z,t in [([1.,float('nan')],0),([1.,float('inf')],0),([[1.,2.]],0),([1.],0),([1.,2.],True),([1.,2.],2)]:
            with self.assertRaises(ValueError):metrics(z,t)

    def test_all_actual_eight_guards_reuse_existing_source_and_v104_captures_once(self):
        base=ROOT/'traces/guarded-response/model-v104';p=read(base/'protocol.json');r=read(base/'results.json')
        cases=choose_cases(p,r);self.assertEqual(len(cases),8);self.assertEqual(len({v['source_on'] for v in cases}),8)
        self.assertEqual({v['backend'] for v in cases},{'CPU','Metal'})
        self.assertEqual(len({v['name'] for v in cases}),4)
        bad=deepcopy(r);bad['fixed'].append(next(v for v in bad['fixed'] if v['trace_file']==cases[0]['source_on']))
        with self.assertRaisesRegex(ValueError,'Ambiguous'):choose_cases(p,bad)
        bad=deepcopy(p);bad['guard_cases']=bad['guard_cases'][:-1]
        with self.assertRaisesRegex(ValueError,'eight'):choose_cases(bad,r)

    def test_completed_study_cannot_restart_after_attempt_or_results(self):
        for name in ('attempt.json','results.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/name).write_text('{}')
                with mock.patch('experiments.guard_witness_study.verify'),mock.patch('experiments.guard_witness_study.native',side_effect=AssertionError('must not run')):
                    with self.assertRaisesRegex(ValueError,'restart'):run(p)
