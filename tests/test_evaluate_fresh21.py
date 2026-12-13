import unittest
from experiments.readout_fresh21 import fresh_tasks
from experiments.evaluate_fresh21 import assess,totals
from gguf_debugger.python_cases import evaluate_python_cases


class Fresh21EvaluationTests(unittest.TestCase):
    def rec(self,task,suffix):
        return {'completion':suffix,'completion_hex':suffix.encode().hex(),'token_ids':[1,151645] if suffix else [151645],'stop_reason':'eog',
            'evaluation':evaluate_python_cases(task['evaluation_prefix'],suffix,task['name'],task['arguments'],task['examples'])}

    def test_conditioned_stop_uses_given_expression_without_counting_generated_content(self):
        task=next(t for t in fresh_tasks() if t['name']=='f21_magnitude_only');score=assess(task,self.rec(task,''))['metrics']
        self.assertEqual(score['primary_pass'],8);self.assertEqual(score['condition_primary_success'],1)
        self.assertEqual(score['content_tokens'],0);self.assertEqual(score['generated_tokens_including_EOG'],1)

    def test_valid_given_expression_does_not_make_required_continuation_correct(self):
        task=next(t for t in fresh_tasks() if t['name']=='f21_magnitude_plus_bias')
        bad=assess(task,self.rec(task,''))['metrics'];good=assess(task,self.rec(task,' + bias'))['metrics']
        self.assertEqual(bad['condition_primary_success'],0);self.assertGreater(bad['primary_fail'],0);self.assertEqual(good['primary_pass'],8);self.assertEqual(good['condition_primary_success'],1)

    def test_uncovered_generated_syntax_never_counts_as_success(self):
        task=fresh_tasks()[0];score=assess(task,self.rec(task,' left.bit_length()'))['metrics']
        self.assertEqual(score['primary_unknown'],8);self.assertEqual(score['condition_primary_success'],0);self.assertEqual(score['all_examples_known_pass'],0)

    def test_strata_and_backends_are_kept_separate(self):
        task=next(t for t in fresh_tasks() if t['name']=='f21_magnitude_only');score=assess(task,self.rec(task,''))
        records=[{'backend':b,'model':'M','condition':c,'assessment':score} for b,c in [('CPU','conditioned_stop'),('CPU','full_return'),('Metal','conditioned_stop')]]
        self.assertEqual(len(totals(records)),3);self.assertEqual(totals(records)['CPU/M/conditioned_stop']['content_tokens'],0)
