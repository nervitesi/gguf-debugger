from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from experiments.eos_matrix_model import rounded_addition,budget,observed_cohorts,export


class EOSMatrixModelTests(unittest.TestCase):
    def test_matrix_sum_rounds_once_after_all_factors_preserving_parent_round(self):
        # Rounding after each factor would lose both half-ULP increments.
        factors=[{'direction':[2**-24],'solution':[1.]},{'direction':[2**-24],'solution':[1.]}]
        self.assertEqual(rounded_addition([[1.]],factors)[0,0],1.+2**-23)
        # fsum keeps a small factor between cancelling large terms.
        factors=[{'direction':[x],'solution':[1.]} for x in (2**53,1.,-2**53)]
        self.assertEqual(rounded_addition([[2.]],factors)[0,0],3.)

    def test_per_cell_factors_nonfinite_and_invalid_shapes(self):
        factors=[{'direction':[.125,-.5],'solution':[2.,-1.]},{'direction':[.5,.5],'solution':[1.,1.]}]
        np.testing.assert_array_equal(rounded_addition([[1.,2.],[3.,4.]],factors),[[1.75,2.375],[2.5,5.]])
        for f in ([],[{'direction':[float('nan')],'solution':[1.]}],[{'direction':[1.,2.],'solution':[1.]}]):
            with self.assertRaises(ValueError):rounded_addition([[1.]],f)

    def test_all708_native_and_five_blind_models_counted(self):
        b=budget({'seen':[{}]*210},[{}]*14,[{}]*14,[{}]*44,[{}]*16)
        self.assertEqual(b,{'fixed_off_on':120,'known_candidate':420,'fresh18_five_models':140,'development_candidate':28});self.assertEqual(sum(b.values()),708)

    def test_historical_v110_candidate_is_not_mislabeled_v97(self):
        old={'groups':{'seen':[{'name':'task'}]},'evaluation':[{'name':'fresh17'}]}
        records=[];fresh=[]
        for b in ('CPU','Metal'):
            refs={m:{'task':'task','backend':b,'trace':m} for m in ('source','incumbent','v97')}
            records.append({'task':'task','backend':b,'trace':'v110','group':'seen','baselines':refs})
            fresh.extend({'task':'fresh17','backend':b,'trace':m,'model':m} for m in ('source','incumbent','v97','candidate'))
        groups,rows=observed_cohorts(old,{'known':records,'fresh':fresh})
        self.assertEqual(rows['v110']['seen'][0]['trace'],'v110');self.assertEqual(rows['v97']['seen'][0]['trace'],'v97')
        self.assertEqual(rows['v110']['old_fresh_v110'][0]['trace'],'candidate');self.assertEqual(rows['v97']['old_fresh_v110'][0]['trace'],'v97')

    def test_export_attempt_cannot_be_implicitly_repeated(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'protocol.json').write_text('{}');Path(d,'export-attempt.json').write_text('{}')
            with patch('experiments.eos_matrix_model.verify'):
                with self.assertRaisesRegex(ValueError,'second'):export(d)

    def test_actual_F32_GGUF_writer_matches_once_rounded_matrix(self):
        from dataclasses import replace
        import struct
        from fixture_gguf import _tiny_llama,make_gguf
        from gguf_debugger.reader import GGUF
        from gguf_debugger.last_ffn import sha
        from gguf_debugger.mixed_ffn import preview_mixed_ffn,export_mixed_ffn_values
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tensors,metadata=_tiny_llama()
            tensors=[replace(t,kind=0,payload=struct.pack('<2048f',*([1.]*2048))) if t.name=='blk.0.ffn_down.weight' else t for t in tensors]
            source=make_gguf(tensors,metadata).write(root/'source.gguf')
            with GGUF(source) as model:tensor=model.tensor('blk.0.ffn_down.weight')
            factors=[{'direction':[2**-24]+[0.]*31,'solution':[1.]} for _ in range(2)]
            patch={'schema':1,'method':'dense_last_ffn_f32_v1','source_sha256':sha(source),'tensor':tensor,'columns':[1],'factors':factors,'max_columns':512}
            preview=preview_mixed_ffn(source,patch);result=export_mixed_ffn_values(source,patch,root/'candidate.gguf',expected_sha256=preview['sha256'])
            with GGUF(root/'candidate.gguf') as model:
                target=model.tensor(tensor['name'])
                with (root/'candidate.gguf').open('rb') as f:f.seek(target['file_offset']);values=struct.unpack('<2048f',f.read(8192))
            self.assertEqual(values[1],rounded_addition([[1.]],factors=[{'direction':[2**-24],'solution':[1.]} for _ in range(2)])[0,0])
            self.assertEqual(result['changed_numeric_coefficients'],1);self.assertEqual(values[0],1.)
