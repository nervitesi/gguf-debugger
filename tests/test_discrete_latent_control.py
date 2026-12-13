import tempfile,copy,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.discrete_latent_control import hard_step


class DiscreteLatentControlTests(unittest.TestCase):
    def test_exact_single_token_embedding_and_greedy_choice(self):
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'rows';rows=np.arange(64,dtype='<f2').reshape(32,2)/8;file.write_bytes(rows.tobytes())
            reader=SimpleNamespace(path=file,tensor=lambda _: {'type_id':1,'shape':[2,32],'file_offset':0})
            logits=np.zeros(32,dtype='<f4');logits[7]=logits[9]=5
            event={'sampled_token_ids':[7],'input_state_offset_bytes':0,'soft_distribution':{'logits_offset_bytes':0,'support_token_ids':[7],'weights':[1.],'mixture_entropy':0.}}
            state=rows[7].astype('<f4');self.assertEqual(hard_step(event,logits,state,reader,2,32),7)
            wrong=copy.deepcopy(event);wrong['sampled_token_ids']=[9]
            with self.assertRaises(AssertionError):hard_step(wrong,logits,state,reader,2,32)
            wrong=copy.deepcopy(event);wrong['soft_distribution']['weights']=[.9,.1]
            with self.assertRaises(AssertionError):hard_step(wrong,logits,state,reader,2,32)
            wrong_state=state.copy();wrong_state[0]+=.01
            with self.assertRaises(AssertionError):hard_step(event,logits,wrong_state,reader,2,32)
            wrong=copy.deepcopy(event);wrong['soft_distribution']['logits_offset_bytes']=128
            with self.assertRaises(AssertionError):hard_step(wrong,logits,state,reader,2,32)


if __name__=='__main__':unittest.main()
