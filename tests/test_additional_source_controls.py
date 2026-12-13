import copy,unittest
from experiments.additional_source_controls import select_original,outcome,NAMES
from experiments.compiled_receipt_mcp_study import ROOT,read

class AdditionalSourceControlsTests(unittest.TestCase):
    def test_only_original_authorized_unscaffolded_targets_selected(self):
        p=read(ROOT/'traces/readout-margin/model-v97/protocol.json');tasks=select_original(p)
        self.assertEqual(tuple(t['name'] for t in tasks),NAMES)
        bad=copy.deepcopy(p);bad['groups']['new_development_v82'][0]['role']='heldout'
        # Locate the actual selected entry rather than relying on group order.
        for t in bad['groups']['new_development_v82']:
            if t['name']==NAMES[0]:t['role']='heldout'
        with self.assertRaises(ValueError):select_original(bad)
    def test_correct_extracted_code_at_cutoff_is_not_completed_function(self):
        r=outcome(['pass']*10,'token_limit');self.assertTrue(r['all10_functional']);self.assertFalse(r['all10_functional_and_EOG'])
        self.assertTrue(outcome(['pass']*10,'eog')['all10_functional_and_EOG'])
    def test_unknown_or_one_wrong_stress_case_is_not_full_success(self):
        for last in ('unknown','fail'):
            r=outcome(['pass']*9+[last],'eog');self.assertFalse(r['all10_functional_and_EOG'])
        with self.assertRaises(ValueError):outcome(['pass']*9,'eog')
