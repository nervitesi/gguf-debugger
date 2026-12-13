import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from gguf_debugger.provenance import source_stat
from experiments.eos_model_audit_continuation import prepare_audit_runtime,run,check
from experiments.response_trajectory_study import bind


class EOSFinalAuditContinuationTests(unittest.TestCase):
    def test_only_standard_identity_dependency_and_exact_report_scalar_writer_are_supplied(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();seen=[];module=SimpleNamespace(save=lambda p,v:seen.append(v))
            prepare_audit_runtime(module,root);self.assertIs(module.source_stat,source_stat)
            module.save(root/'audit.json',{'count':np.int64(628)})
            self.assertEqual(json.loads(json.dumps(seen[0])),{'count':628})
            with self.assertRaisesRegex(ValueError,'only writes'):module.save(root.parent/'else.json',{})

    def test_completed_record_mutation_is_detected_before_continuing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'protocol.json').write_text('{}');(root/'continuation-protocol.json').write_text('{}');snapshot=root/'record';snapshot.write_text('original')
            from gguf_debugger.last_ffn import sha
            c={'original_protocol_sha256':sha(root/'protocol.json'),'first_continuation_sha256':sha(root/'continuation-protocol.json'),'code_sha256':{},'input_bindings':bind([snapshot])}
            snapshot.write_text('changed')
            with mock.patch('experiments.eos_model_audit_continuation.first.verify_continuation'):
                with self.assertRaisesRegex(ValueError,'snapshot changed'):check(root,c)

    def test_no_generation_export_or_repeated_stage_is_exposed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'audit-continuation-protocol.json').write_text(json.dumps({'authorized_remaining_stages':['audit','publish']}))
            with mock.patch('experiments.eos_model_audit_continuation.check'):
                for stage in ('export','validate','refit'):
                    with self.assertRaisesRegex(ValueError,'cannot refit'):run(p,stage)
                (p/'audit-continuation-audit-attempt.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'restart'):run(p,'audit')
