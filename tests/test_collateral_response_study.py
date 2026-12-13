import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments import collateral_response_study as study
from experiments.audit_collateral_response import decompose

class CollateralResponseTests(unittest.TestCase):
    def test_full_development_EOS_is_kept_but_evaluation_prefix_is_never_fit_eligible(self):
        source=[621,220,15,476,897,366,220,15,770,481,21,16,151645];bad=source[:9]+[897]+source[9:];records=[]
        for name,group,ids in [('dev_zero_or_negative_61','new_development_v82',source),('signed_unit_marker','old_fresh_v83',[481,16,421,6077])]:
            for backend in ('CPU','Metal'):
                candidate=bad if name=='dev_zero_or_negative_61' else [481,6077,421,6077] if backend=='Metal' else ids
                records.append({'task':name,'group':group,'backend':backend,'token_ids':candidate,'source_record':{'token_ids':ids}})
        p={'groups':{'new_development_v82':[{'name':'dev_zero_or_negative_61'}],'old_fresh_v83':[{'name':'signed_unit_marker'}]}}
        tracks=study.choose_tracks(p,{'known':records});dev,ev=tracks;self.assertEqual(dev['targets'],source);self.assertEqual(dev['contrast_frame'],9);self.assertTrue(dev['future_fit_eligible']);self.assertTrue(dev['complete_response_including_EOS']);self.assertEqual(ev['targets'],[481,16]);self.assertEqual(ev['contrast_frame'],1);self.assertFalse(ev['future_fit_eligible']);self.assertFalse(ev['complete_response_including_EOS'])
        self.assertIsNone(study.first_difference([1,2],[1,2]));self.assertEqual(study.first_difference([1],[1,2]),1)

    def test_source_full_response_is_not_truncated_to_evade_capture_cap(self):
        p={'groups':{'new_development_v82':[{'name':'dev_zero_or_negative_61'}]}};records=[{'task':'dev_zero_or_negative_61','group':'new_development_v82','backend':b,'token_ids':[2]*17,'source_record':{'token_ids':[1]*16+[151645]}} for b in ('CPU','Metal')]
        with self.assertRaisesRegex(ValueError,'never truncate'):study.choose_tracks(p,{'known':records})

    def test_unrounded_factor_sum_and_stored_F32_residual_are_separate_and_conserve_total(self):
        factors=[{'target':2,'source_token_id':0,'direction':[1.,0.],'solution':[.1,.2]},{'target':3,'source_token_id':1,'direction':[0.,1.],'solution':[.3,.4]}];base=np.full((2,2),1e5);unrounded=np.array([[.1,.2],[.3,.4]]);delta=(base+unrounded).astype('<f4').astype(float)-base;x=np.array([.5,1.5]);contrast=np.array([2.,-1.]);r=decompose(factors,x,contrast,delta)
        self.assertAlmostEqual(r['unrounded_factor_sum'],-.05);self.assertAlmostEqual(r['actual_stored_F32_sum'],float(contrast@delta@x));self.assertGreater(abs(r['stored_F32_rounding_residual']),1e-4);self.assertAlmostEqual(r['unrounded_factor_sum']+r['stored_F32_rounding_residual'],r['actual_stored_F32_sum']);self.assertFalse(r['factor_interventions_verified'])

    def test_restart_is_refused_before_any_native_or_MCP_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'protocol.json').write_text('{}');(root/'results.json').write_text('{}')
            with mock.patch.object(study,'verify'),mock.patch.object(study,'native') as native,mock.patch.object(study,'stdio_client') as mcp:
                with self.assertRaisesRegex(ValueError,'restart'):asyncio.run(study.run(root))
            native.assert_not_called();mcp.assert_not_called()
