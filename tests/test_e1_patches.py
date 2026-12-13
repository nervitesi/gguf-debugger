"""Standard-library checks on synthetic compact row material."""
from hashlib import sha256
import unittest

from research.e1.patches import recipe


class TestPatchRecipe(unittest.TestCase):
    def setUp(self):
        raw = b'\x00\x3c' * 896
        self.row = dict(row_id=3, source_row_sha256='1'*64, row_f16le_hex=raw.hex(),
                        new_row_sha256=sha256(raw).hexdigest())
        self.patch = dict(arm='a', admission_sha256='proof', tensor='output.weight', width=896,
                          source_file_sha256='base', output_file_sha256='edited', rows=[self.row])
        self.receipt = dict(passed=True, arm='a', edited_ids=[3], original_source_sha256='base',
                            model_sha256='edited')

    def test_exact_f16(self):
        rows = recipe(self.receipt, self.patch, 'proof', [3])
        self.assertEqual(rows[0]['values'], [1.] * 896)

    def test_rejects_repeated_or_mismatched_cells(self):
        self.row['row_f16le_hex'] = '00' * 1792
        with self.assertRaisesRegex(ValueError, 'Row bytes'):
            recipe(self.receipt, self.patch, 'proof', [3])
        self.patch['rows'].append(self.row)
        with self.assertRaisesRegex(ValueError, 'Patch coverage'):
            recipe(self.receipt, self.patch, 'proof', [3])

    def test_rejects_wrong_base_or_unapproved_candidate(self):
        self.patch['source_file_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Model identifiers'):
            recipe(self.receipt, self.patch, 'proof', [3])
        self.receipt['passed'] = False
        with self.assertRaisesRegex(ValueError, 'admission'):
            recipe(self.receipt, self.patch, 'proof', [3])
