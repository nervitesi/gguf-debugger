import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from experiments import audit_eos_matrix_model as original,audit_eos_matrix_bytes as corrected
from experiments.eos_matrix_model_continuation import corrected_source,run


class EOSMatrixModelContinuationTests(unittest.TestCase):
    def test_correction_is_exactly_three_local_name_replacements(self):
        self.assertEqual(inspect.getsource(corrected.byte_check),corrected_source(inspect.getsource(original.byte_check)))

    def fixture(self,root):
        source=root/'source';parent=root/'parent';candidate=root/'candidate'
        for f in (source,parent,candidate):f.write_bytes(f.name.encode())
        digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        down={'name':'down','dimensions':[4864,896],'type':'F32','file_offset':0};entries=[down]+[{'name':'other'+str(i),'dimensions':[1],'type':'F32','file_offset':i+1} for i in range(289)]
        old=np.ones((896,4864),dtype='<f4');new=old.copy();new[0,:512]=1.+2**-23
        t=np.zeros((512,8));t[:,:2]=1.;d=np.zeros((896,8));d[0,:2]=2**-24
        factors=[{'target':151645,'source_token_id':421,'solution':t[:,k].tolist(),'direction':d[:,k].tolist()} for k in range(8)]
        plan=root/'matrix-plan.json';plan.write_text(json.dumps({'input_basis':t.tolist(),'directions':d.tolist()}))
        p={'source':str(source),'parent_v97':str(parent),'source_sha256':digest(source),'parent_sha256':digest(parent),'source_matrix_plan_file':str(plan),'factors':factors,'down':down,'columns':list(range(512))}
        (root/'protocol.json').write_text(json.dumps(p))
        rec={'method':'serialized_parent_joint_EOS_matrix_F32_research_v111','protocol_sha256':digest(root/'protocol.json'),'source_matrix_plan_file':str(plan),'source_matrix_plan_sha256':digest(plan),'factors':factors,'candidate_sha256':digest(candidate),'selected_stored_F32_sha256':hashlib.sha256(new[:,:512].tobytes()).hexdigest(),'changed_numeric_coefficients':512}
        (root/'model-receipt.json').write_text(json.dumps(rec));(root/'plan-results.json').write_text(json.dumps({'export':{'file':str(candidate)},'candidate_sha256':digest(candidate)}))
        class Model:
            metadata_end=0
            def __init__(self,*args):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def validate(self):return {'complete':True}
            def tensors(self,**kw):return {'items':entries}
        def payload(file,tensor):return (new if Path(file)==candidate else old).tobytes() if tensor['name']=='down' else b'other'
        return Model,payload,new

    def test_original_shadowing_error_reproduced_and_corrected_full_loop_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model,payload,_=self.fixture(root)
            with patch.object(original,'verify'),patch.object(original,'GGUF',model),patch.object(original,'payload',payload):
                with self.assertRaises(KeyError):original.byte_check(root)
            self.assertFalse((root/'byte-audit.json').exists())
            with patch.object(corrected,'verify'),patch.object(corrected,'GGUF',model),patch.object(corrected,'payload',payload):r=corrected.byte_check(root)
            self.assertEqual(r['scalar_F32_cells_checked'],458752);self.assertIs(type(r['changed_numeric_cells']),int);self.assertEqual(r['changed_numeric_cells'],512)

    def test_wrong_cell_refused_before_any_success_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model,payload,new=self.fixture(root);new[0,0]=1.
            with patch.object(corrected,'verify'),patch.object(corrected,'GGUF',model),patch.object(corrected,'payload',payload):
                with self.assertRaises(AssertionError):corrected.byte_check(root)
            self.assertFalse((root/'byte-audit.json').exists())

    def test_no_export_refit_or_implicit_stage_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'continuation-protocol.json').write_text(json.dumps({'authorized_stages':['byte_check'],'candidate_sha256':'fixed'}))
            with patch('experiments.eos_matrix_model_continuation.check'):
                with self.assertRaisesRegex(ValueError,'export or refit'):run(root,'export')
                (root/'continuation-byte_check-attempt.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'restart'):run(root,'byte_check')
