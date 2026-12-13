import unittest
from experiments.review_source_reference_forks import classify_reference

class ReferenceForkReviewTests(unittest.TestCase):
    def test_valid_expression_with_extra_suffix_is_not_mislabeled_from_BPE_difference(self):
        ref=b' -(-top // bottom)';completion=ref+b'\n'+bytes([96])*3
        r=classify_reference(ref.hex(),completion.hex(),True)
        self.assertTrue(r['authored_reference_byte_prefix_preserved'])
        self.assertEqual(r['interpretation'],'reference_bytes_preserved_extra_suffix_or_token_boundary')
        self.assertFalse(r['semantic_failure_proven_by_token_difference'])
    def test_incorrect_reference_text_difference_still_requires_semantic_flags(self):
        r=classify_reference(b' (abs(top)//abs(bottom))'.hex(),b' (top//bottom)'.hex(),False)
        self.assertFalse(r['authored_reference_byte_prefix_preserved']);self.assertFalse(r['all_examples_pass'])
        self.assertFalse(r['semantic_failure_proven_by_token_difference'])
