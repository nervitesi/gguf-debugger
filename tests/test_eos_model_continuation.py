import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.eos_model_continuation import json_scalars,run


class EOSModelContinuationTests(unittest.TestCase):
    def test_numpy_integer_failure_reproduced_and_exactly_normalized_without_rounding(self):
        report={'count':np.int64(458752),'large':np.int64(2**63-1),'nested':[np.bool_(True),{'n':np.uint64(2**64-1)}]}
        with self.assertRaises(TypeError):json.dumps(report,allow_nan=False)
        r=json_scalars(report);self.assertEqual(json.loads(json.dumps(r)),{'count':458752,'large':2**63-1,'nested':[True,{'n':2**64-1}]})
        self.assertIs(type(r['count']),int);self.assertIs(type(r['nested'][0]),bool)

    def test_unsupported_arrays_objects_and_nonfinite_still_fail(self):
        for value in (np.array([1,2]),object()):
            with self.assertRaises(TypeError):json.dumps(json_scalars({'x':value}),allow_nan=False)
        with self.assertRaises(ValueError):json.dumps(json_scalars({'x':float('nan')}),allow_nan=False)

    def test_continuation_has_no_refit_or_export_stage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'continuation-protocol.json').write_text(json.dumps({'authorized_remaining_stages':['byte_check']}))
            with mock.patch('experiments.eos_model_continuation.verify_continuation'):
                for stage in ('export','freeze','refit'):
                    with self.assertRaisesRegex(ValueError,'cannot export or refit'):run(p,stage)

    def test_completed_or_attempted_stage_cannot_restart_implicitly(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'continuation-protocol.json').write_text(json.dumps({'authorized_remaining_stages':['byte_check']}));(p/'continuation-byte_check-attempt.json').write_text('{}')
            with mock.patch('experiments.eos_model_continuation.verify_continuation'):
                with self.assertRaisesRegex(ValueError,'restart'):run(p,'byte_check')
