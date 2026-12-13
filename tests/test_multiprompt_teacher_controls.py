import unittest

import numpy as np

from experiments.multiprompt_teacher_controls import target_roles, teacher_metrics


class TeacherControlTests(unittest.TestCase):
    def test_target_EOS_is_not_replayed_and_all_roles_retained(self):
        content = list(range(28))
        labels = np.array([-1] * 3 + content + [151645], dtype=np.int32)
        roles = target_roles(3, content, labels)
        self.assertEqual(len(roles), 29)
        self.assertEqual(roles[-1], {'source_row': 31, 'frame': 28, 'target_token_id': 151645})
        self.assertEqual([r['source_row'] for r in roles], list(range(3, 32)))

    def test_wrong_labels_short_path_or_replayed_EOS_rejected(self):
        content = list(range(28))
        labels = np.array(content + [151645])
        with self.assertRaises(ValueError):
            target_roles(0, content[:-1], labels)
        wrong = content.copy(); wrong[-1] = 151645
        with self.assertRaises(ValueError):
            target_roles(0, wrong, np.array(wrong + [151645]))
        labels[-1] = 4
        with self.assertRaises(ValueError):
            target_roles(0, content, labels)

    def test_exact_margin_no_epsilon_and_argmax_alone_not_enough(self):
        a = np.array([1., 2., -3.], dtype='<f4')
        self.assertTrue(teacher_metrics(a, 1)['passed'])
        a[1] = np.nextafter(np.float32(2.), np.float32(0.))
        self.assertEqual(teacher_metrics(a, 1)['native_argmax'], 1)
        self.assertFalse(teacher_metrics(a, 1)['passed'])
        a[1] = 1.
        self.assertFalse(teacher_metrics(a, 1)['passed'])

    def test_invalid_or_partial_logits_and_target_rejected(self):
        for row, target in [(np.array([1., np.nan], dtype='<f4'), 0),
                            (np.array([1., 2.], dtype='<f8'), 1),
                            (np.array([[1., 2.]], dtype='<f4'), 1),
                            (np.array([1., 2.], dtype='<f4'), True),
                            (np.array([1., 2.], dtype='<f4'), 2)]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                teacher_metrics(row, target)


if __name__ == '__main__':
    unittest.main()
