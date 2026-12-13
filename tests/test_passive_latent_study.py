import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.passive_latent_study import soft_distribution,independent_soft,CONDITIONS


class PassiveLatentTests(unittest.TestCase):
    def test_support_truncation_temperature_and_tie_break(self):
        ids,w=soft_distribution(np.zeros(40,dtype=np.float32))
        self.assertEqual(list(ids),list(range(10)));np.testing.assert_allclose(w,.1)
        row=np.full(40,-1000,dtype=np.float32);row[7]=1000
        ids,w=soft_distribution(row);self.assertEqual(list(ids),[7]);self.assertEqual(list(w),[1.])
        row=np.linspace(0,3,40,dtype=np.float32);ids,w=soft_distribution(row)
        self.assertTrue(np.all(np.diff(ids)<0));self.assertAlmostEqual(float(w.sum()),1.)
        self.assertAlmostEqual(float(w[0]/w[1]),np.exp(float(row[ids[0]]-row[ids[1]])/.6),places=6)

    def test_invalid_distribution_input_rejected(self):
        for row in (np.zeros(10),np.full(40,np.nan),np.zeros((2,40)),np.full(40,np.inf)):
            with self.subTest(shape=row.shape),self.assertRaises(AssertionError):soft_distribution(row)

    def test_independent_embedding_audit_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'rows.bin';rows=np.array([np.full(896,1.),np.full(896,-2.),np.full(896,3.)],dtype='<f2');path.write_bytes(rows.tobytes())
            reader=SimpleNamespace(path=path,data_offset=0,tensor=lambda _: {'type_id':1,'shape':[896,151936],'offset':0})
            logits=np.full(151936,-1000,dtype='<f4');logits[:3]=[4.,3.,2.]
            ids,w=soft_distribution(logits);actual=sum(float(p)*rows[int(t)].astype(float) for t,p in zip(ids,w)).astype('<f4')
            distribution={'logits_offset_bytes':0,'support_token_ids':list(map(int,ids)),'weights':list(w),'temperature':.6,'filter_top_k':30,'filter_top_p':.95,'max_mixture_support':10,'mixture_entropy':float(-np.sum(w*np.log(w)))}
            event={'soft_distribution':distribution,'input_state_offset_bytes':0}
            independent_soft(event,logits,actual,reader)
            bad=actual.copy();bad[0]+=.01
            with self.assertRaises(AssertionError):independent_soft(event,logits,bad,reader)
            distribution['weights'][0]+=.01
            with self.assertRaises(AssertionError):independent_soft(event,logits,actual,reader)

    def test_prospective_comparators_same_two_steps(self):
        self.assertEqual(CONDITIONS,[('standard0','standard',0),('capture0','capture',0),('hidden2','hidden',2),('zero2','zero',2),('soft2','soft',2)])
        s=Path('native/latent_feedback_passive.cpp').read_text()
        self.assertIn('cp.embeddings=false;',s)
        self.assertIn('ggml_backend_tensor_get(t,o.values.data()',s)
        self.assertNotIn('llama_get_embeddings_ith(',s)


if __name__=='__main__':unittest.main()
