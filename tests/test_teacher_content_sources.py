import unittest
from experiments.teacher_content_sources import teacher_steps


class TeacherContentSourcesTests(unittest.TestCase):
    def test_every_content_prediction_and_final_EOG_has_exact_forced_past(self):
        content=[320,3435,1445,8];steps=teacher_steps(content)
        self.assertEqual(len(steps),5)
        for i,s in enumerate(steps):
            self.assertEqual(s['frame'],i);self.assertEqual(s['forced_past'],content[:i])
            self.assertEqual(s['target_token_id'],content[i] if i<4 else 151645)
        self.assertEqual(content,[320,3435,1445,8])

    def test_special_EOG_boolean_and_oversize_tokens_are_rejected(self):
        for content in ([],[True],[151645],[151644],[151643],[-1],[151936],[1]*64):
            with self.subTest(content=content),self.assertRaises(ValueError):teacher_steps(content)

    def test_full_vocabulary_memory_boundary_is_supported_without_replaying_EOG(self):
        self.assertEqual(len(teacher_steps([1]*63,vocab=262144,eog=262143)),64)
        self.assertEqual(teacher_steps([1],vocab=2,eog=0)[-1]['target_token_id'],0)
        with self.assertRaises(ValueError):teacher_steps([0],vocab=2,eog=0)
