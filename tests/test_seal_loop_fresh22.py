import json,tempfile,unittest
from pathlib import Path
from experiments.seal_loop_fresh22 import latent_case_inventory
from experiments.freeze_circuit_fresh19 import disjoint


class NestedPromptInventoryTests(unittest.TestCase):
    def test_prompts_inside_latent_records_are_not_missed_by_header_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'latent.jsonl'
            path.write_text(json.dumps({'event':'run','method':'discrete_greedy_matched_control_v124'})+'\n'+json.dumps({'event':'case','prompt_token_ids':[7,8,9]})+'\n')
            records,ids=latent_case_inventory([path]);self.assertEqual(ids,[(7,8,9)]);self.assertEqual(records[0]['line'],2)
            with self.assertRaises(ValueError):disjoint([{'name':'new','prompt_token_ids':[7,8,9]}],ids)

    def test_invalid_nested_token_ids_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'latent.jsonl'
            path.write_text(json.dumps({'event':'run','method':'latent_feedback'})+'\n'+json.dumps({'prompt_token_ids':[True]})+'\n')
            with self.assertRaises(ValueError):latent_case_inventory([path])
