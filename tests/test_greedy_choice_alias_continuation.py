import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from experiments.greedy_choice_alias_continuation import checked_aliases, reuse_prefix


class AliasContinuationTests(unittest.TestCase):
    def test_alias_requires_full_byte_identity(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'raw', Path(d)/'named'; a.write_bytes(b'original'); b.write_bytes(a.read_bytes())
            digest = hashlib.sha256(a.read_bytes()).hexdigest()
            self.assertEqual(checked_aliases([str(a), str(b)], digest), [str(a.resolve()), str(b.resolve())])
            b.write_bytes(b'changed!')
            with self.assertRaises(ValueError): checked_aliases([str(a), str(b)], digest)

    def test_alias_rejects_empty_and_duplicate_paths(self):
        for declared in ([], ['/a', '/a']):
            with self.assertRaises(ValueError): checked_aliases(declared, 'unused')

    def test_reuse_is_exact_ordered_prefix_and_does_not_mutate_old_rows(self):
        case = {'kind': 'regression', 'lost_examples': [{'index': 1}], 'record': {
            'group': 'g', 'task': 't', 'backend': 'CPU', 'trace': 'after',
            'baselines': {'v97': {'trace': 'before'}}}}
        p = {'cases': [case, copy.deepcopy(case)]}
        row = {'group': 'g', 'task': 't', 'backend': 'CPU', 'kind': 'regression',
               'before_trace': 'before', 'after_trace': 'after', 'lost_examples': [{'index': 1}]}
        initial = {'cases': [row]}; reused = reuse_prefix(p, initial)
        reused[0]['lost_examples'].clear(); self.assertTrue(row['lost_examples'])
        for field in ('backend', 'before_trace', 'after_trace', 'lost_examples'):
            altered = copy.deepcopy(initial); altered['cases'][0][field] = 'wrong'
            with self.assertRaises(ValueError): reuse_prefix(p, altered)
        for rows in ([], [row, row]):
            with self.assertRaises(ValueError): reuse_prefix(p, {'cases': rows})


if __name__ == '__main__': unittest.main()
