import copy,unittest
from experiments.content_readout_sources import source_task,suffix_tokens


def protocol():
    return {'groups':{'new_development_v84':[{'name':'dev_trunc_full_expression','role':'new_development_only_never_claim_as_heldout','authored_scaffold':'','arguments':['n','d'],'prompt':'chat: def task: return','prefix':'def task: return','reference':' (abs(n)//abs(d)) * (1 if (n<0)==(d<0) else -1)'}]}}


class ContentSourceOwnershipTests(unittest.TestCase):
    def test_only_original_explicitly_authorized_unscaffolded_source_selected(self):
        p=protocol();self.assertEqual(source_task(p)['name'],'dev_trunc_full_expression')
        for key,value in [('role','evaluation_only_never_fit'),('authored_scaffold',' abs(n)'),('arguments',['x','y'])]:
            changed=copy.deepcopy(p);changed['groups']['new_development_v84'][0][key]=value
            with self.assertRaises(ValueError):source_task(changed)
        p['groups']['new_development_v84']*=2
        with self.assertRaises(ValueError):source_task(p)

    def test_native_whole_prompt_boundary_is_required_for_desired_tokens(self):
        self.assertEqual(suffix_tokens([1,2,3],[1,2,3,4,5]),[4,5])
        for prefix,combined in [([1,2],[1,3,4]),([1,2],[1,2]),([],[1]),([True],[True,2]),([1],[1,-1])]:
            with self.assertRaises(ValueError):suffix_tokens(prefix,combined)
