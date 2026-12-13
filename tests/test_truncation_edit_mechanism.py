import json
from pathlib import Path
import tempfile
import unittest
from experiments.truncation_edit_mechanism import freeze


class PosthocEditMechanismFreezeTests(unittest.TestCase):
    def test_partial_source_error_is_diagnosed_without_rewriting_refused_healthy_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);receipt=d/'receipt.json';receipt.write_text('{}')
            task={'name':'partial','authored_scaffold':' -(abs(n)//abs(d)) if n*d','reference':' < 0 else abs(n)//abs(d)','arguments':['n','d']}
            def ev(flags):return {'status':'logic_failure','examples_total':len(flags),'examples':[{'passed':v} for v in flags]}
            records=[{'task':'partial','backend':b,'source_prefill_argmax':961,'free':{'source':{'evaluation':ev([True]*6),'stress_evaluation':ev([False]*4)},'candidate':{'token_ids':[861],'evaluation':ev([True,True,False,False,False,False]),'stress_evaluation':ev([False]*4)}}} for b in ('CPU','Metal')]
            files={'protocol.json':{'input_bindings':{},'code_sha256':{},'source':'source.gguf','candidate':'candidate.gguf','source_sha256':'a'*64,'candidate_sha256':'b'*64,'receipt_file':str(receipt),'development':[task]},'results.json':{'status':'completed','records':records},'audit.json':{'status':'passed'},'selection.json':{'selected_name':None,'status':'no_eligible_regressing_prefill_refused'}}
            for name,v in files.items():(d/name).write_text(json.dumps(v))
            before=(d/'selection.json').read_bytes();freeze(d);p=json.loads((d/'edit-mechanism/protocol.json').read_text());self.assertEqual(p['selected_name'],'partial');self.assertEqual(p['desired_reference_first_piece'],' <');self.assertEqual(p['expected_new_native_inferences'],4);self.assertEqual(p['new_weight_plans'],0);self.assertEqual(p['ranked_partial_source_damage_cases'],[[8,'partial']]);self.assertEqual(before,(d/'selection.json').read_bytes())
            with self.assertRaises(FileExistsError):freeze(d)
