from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from experiments.response_guard_cohort import fresh_tasks,development_tasks
from experiments.response_guard_preflight import guard_geometry,assistant_boundary,ROOT,read,run,resume
from experiments.audit_full_response import semantic
from gguf_debugger.python_cases import evaluate_python_cases


class ResponseGuardPreflightTests(unittest.TestCase):
    def test_assistant_boundary_matches_runtime_suffix_despite_special_chat_tokens(self):
        prefix=[77091,198,750,8];runtime=[151644,8948,151645,151644]+prefix
        self.assertEqual(assistant_boundary(prefix,prefix+[2651,3647],runtime),2651)
        for a,b,c in [([],[],runtime),(prefix,prefix,runtime),(prefix,prefix+[1],runtime+[9]),(prefix,[1]+prefix,runtime)]:
            with self.assertRaises(ValueError):assistant_boundary(a,b,c)

    def test_continuation_attempt_refuses_restart(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'continuation-protocol.json').write_text('{}');(p/'continuation-attempt.json').write_text('{}')
            with mock.patch('experiments.response_guard_preflight.verify'):
                with self.assertRaisesRegex(ValueError,'restart'):resume(p)

    def test_fresh16_all88_references_and_dev_references_independent_of15seen(self):
        old=read(ROOT/'traces/direction-scale/model-v98/protocol.json');seen=[t for ts in old['groups'].values() for t in ts]+old['evaluation']
        fresh=fresh_tasks();dev=development_tasks();self.assertEqual(len(fresh),10);self.assertEqual(len(dev),8)
        self.assertEqual(len({t['name'] for t in fresh+dev}),18)
        self.assertFalse({t['name'] for t in fresh+dev}&{t['name'] for t in seen})
        self.assertFalse({t['prompt'] for t in fresh+dev}&{t['prompt'] for t in seen})
        self.assertFalse({t['prompt'] for t in fresh}&{t['prompt'] for t in dev})
        count=0
        for t in fresh+dev:
            record={'evaluation':evaluate_python_cases(t['prefix'],t['reference'],t['name'],t['arguments'],t['examples'])}
            self.assertTrue(record['evaluation']['passed'],(t['name'],record))
            for stress in (False,True):
                result=semantic(record,t,stress);self.assertEqual(result['status'],'pass',(t['name'],result))
                if t in fresh:count+=len(result['examples'])
        self.assertEqual(count,88)
        self.assertTrue(all(t['role']=='sixteenth_fresh_evaluation_never_fit' for t in fresh))
        self.assertTrue(all(t['prompt']==t['base_prompt']+t['partial_expression'] and t['reference']==t['partial_expression']+t['suffix'] for t in dev))

    def test_new_guards_compatible_without_dropping_duplicate_protections_or_deriving_U(self):
        a=np.array([[1.,0,0],[1.,0,0]]);b=np.array([[1.,1,0],[0,0,1.]])
        u=np.array([[1.,2,3],[0,0,0],[0,0,0]])
        before=[v.copy() for v in (a,b,u)];r=guard_geometry(a,b,u)
        self.assertEqual(r['old_rows'],2);self.assertEqual(r['old_rank'],1);self.assertEqual(r['old_nullity'],2)
        self.assertEqual(r['independent_guard_rank_in_old_nullspace'],2);self.assertEqual(r['remaining_nullity'],0)
        self.assertTrue(r['zero_guards_compatible_at_declared_tolerance']);self.assertFalse(r['new_weights_derived'])
        for x,y in zip((a,b,u),before):np.testing.assert_array_equal(x,y)

    def test_guard_inside_old_protected_row_space_with_nonzero_response_is_incompatible(self):
        a=np.array([[1.,0,0]]);b=np.array([[1.,0,0]]);u=np.array([[1.,2,3],[0,0,0],[0,0,0]])
        r=guard_geometry(a,b,u);self.assertEqual(r['independent_guard_rank_in_old_nullspace'],0)
        self.assertFalse(r['zero_guards_compatible_at_declared_tolerance']);self.assertEqual(r['unreachable_zero_guard_RHS_max_abs'],3)

    def test_rank_deficient_new_guard_duplicates_retained_and_compatible_rhs_checked(self):
        a=np.array([[1.,0,0]]);b=np.array([[1.,1,0],[1.,1,0]]);u=np.array([[1.,2,3],[0,0,0],[0,0,0]])
        r=guard_geometry(a,b,u);self.assertEqual(r['new_guard_rows'],2);self.assertEqual(r['independent_guard_rank_in_old_nullspace'],1)
        self.assertTrue(r['zero_guards_compatible_at_declared_tolerance'])

    def test_empty_guard_set_and_invalid_dimensions_finite_and_caps(self):
        a=np.array([[1.,0,0]]);u=np.zeros((3,3));r=guard_geometry(a,np.empty((0,3)),u)
        self.assertTrue(r['zero_guards_compatible_at_declared_tolerance']);self.assertEqual(r['new_guard_rows'],0)
        for b in (np.zeros((17,3)),np.zeros((1,2)),np.array([[0.,float('nan'),0.]])):
            with self.assertRaises(ValueError):guard_geometry(a,b,u)

    def test_attempt_or_results_refuse_restart(self):
        for name in ('attempt.json','results.json'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'protocol.json').write_text('{}');(p/name).write_text('{}')
                with mock.patch('experiments.response_guard_preflight.verify'):
                    with self.assertRaisesRegex(ValueError,'restart'):run(p)
