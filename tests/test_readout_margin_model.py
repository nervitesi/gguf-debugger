from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.readout_margin_model import fixed_factors,materialize,export,validate


class ReadoutMarginModelTests(unittest.TestCase):
    def test_factor_contract_keeps_every_U_boost_and_column_before_materialization(self):
        prior={'columns':[0,2],'factors':[{'target':1,'source_token_id':2,'boost':3.,'solution':[1.,2.],'direction':[1.,0.]}]}
        plan=deepcopy(prior);plan['factors'][0]['direction']=[.1,.3]
        self.assertEqual(fixed_factors(prior,plan),plan['factors'])
        for key,value in [('solution',[1.,3.]),('boost',4.),('source_token_id',3),('target',2)]:
            bad=deepcopy(plan);bad['factors'][0][key]=value
            with self.assertRaisesRegex(ValueError,'retained response'):fixed_factors(prior,bad)
        bad=deepcopy(plan);bad['columns']=[0,1]
        with self.assertRaisesRegex(ValueError,'support'):fixed_factors(prior,bad)

    def test_F32_rounding_uses_original_source_and_fsum_of_signed_factor_terms(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'down';old=np.array([[1.,2.,3.],[4.,5.,6.]],dtype='<f4');p.write_bytes(old.tobytes())
            prior={'source':str(p),'columns':[0,2],'certificate':{'width':2,'hidden':3,'down':{'file_offset':0,'nbytes':24}},'factors':[
                {'target':1,'source_token_id':0,'boost':1.,'solution':[.1,-.2]}, {'target':2,'source_token_id':0,'boost':2.,'solution':[.3,.4]}]}
            plan={'columns':[0,2],'factors':[dict(prior['factors'][0],direction=[.7,-.1]),dict(prior['factors'][1],direction=[-.2,.5])]}
            delta,stored=materialize(prior,plan)
            expected=(old[:,[0,2]].astype(float)+np.array([[.7,-.2],[-.1,.5]])@np.array([[.1,.3],[-.2,.4]]).T).astype('<f4')
            np.testing.assert_array_equal(stored,expected.astype(float));np.testing.assert_array_equal(delta,expected-old[:,[0,2]].astype(float))

    def test_existing_attempt_or_results_never_repeat_export_or_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);(directory/'export-attempt.json').write_text('{}')
            with mock.patch('experiments.readout_margin_model.verify',return_value={}),mock.patch('experiments.readout_margin_model.materialize',side_effect=AssertionError('must not run')):
                with self.assertRaisesRegex(ValueError,'second export'):export(directory)
            (directory/'results.json').write_text('{}')
            planned={'export':{'file':'unused'},'plan':{'candidate_sha256':'x'}}
            with mock.patch('experiments.readout_margin_model.verify',return_value={}),mock.patch('experiments.readout_margin_model.read',return_value=planned),mock.patch('experiments.readout_margin_model.sha',return_value='x'),mock.patch('experiments.readout_margin_model.native',side_effect=AssertionError('must not run')):
                with self.assertRaisesRegex(ValueError,'restart'):validate(directory)
