"""Parent reuse removes repeated solves, never a dependency/publication guard."""
import json
import os
from pathlib import Path
import unittest
from unittest import mock
import test_half_ffn as fixtures
from fixture_compiled_ffn import build
import gguf_debugger.ffn_identifiability as ident
import gguf_debugger.compiled_ffn_proof as compiled
from gguf_debugger.ffn_contrast import _bindings
from gguf_debugger.ffn_response_compare import compare_ffn_responses
from gguf_debugger.last_ffn import sha


class CompiledParentCacheTests(unittest.TestCase):
    trace=fixtures.HalfFFNTests.trace
    allowed=fixtures.HalfFFNTests.allowed

    def setUp(self):
        fixtures.HalfFFNTests.setUp(self);ident._clear_verified_proofs()

    def recipes(self):
        free=build(self,compiled.FREE,'free');parent=Path(json.loads(free.read_text())['original_response_receipt'])
        scale=build(self,compiled.SCALE,'scale',parent_receipt=parent)
        return parent,free,scale

    def call(self,path,**kwargs):return ident.explain_ffn_identifiability(path,self.allowed,**kwargs)

    def test_shared_parent_exactly_derived_once_across_two_compiled_cold_proofs(self):
        parent,free,scale=self.recipes();derive=mock.Mock(wraps=ident._derive)
        with mock.patch.object(ident,'_derive',derive),mock.patch.object(compiled.float_ffn,'_derive',derive):
            compared=compare_ffn_responses(parent,free,str(self.edit),0,2,0,2,self.allowed)
            self.assertEqual(derive.call_count,1)
            self.assertTrue(compared['after']['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])
            cold=self.call(scale);self.assertEqual(derive.call_count,1)
            self.assertFalse(cold['verification_cache']['hit']);self.assertTrue(cold['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])
            warm=self.call(scale);self.assertTrue(warm['verification_cache']['hit']);self.assertEqual(derive.call_count,1)
            # An explicit no-reuse request must bypass both child and parent.
            full=self.call(scale,reuse_verified_receipt=False);self.assertEqual(derive.call_count,2)
            self.assertFalse(full['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])
            self.assertEqual(cold['geometry'],full['geometry'])

    def test_absent_parent_and_changed_parent_verifier_use_full_cold_fallback(self):
        parent,free,scale=self.recipes();derive=mock.Mock(wraps=compiled.float_ffn._derive)
        with mock.patch.object(compiled.float_ffn,'_derive',derive):
            cold=self.call(free);self.assertEqual(derive.call_count,1)
            self.assertFalse(cold['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])
        ident._clear_verified_proofs();self.call(parent)
        # Legacy creator and current compiled-parent verifier now differ.
        derive=mock.Mock(wraps=compiled.float_ffn._derive)
        with mock.patch.object(compiled.float_ffn,'_derive',derive):
            result=self.call(scale);self.assertEqual(derive.call_count,1)
            self.assertFalse(result['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])

    def test_stale_parent_dependency_restored_mtime_refuses_without_rederiving(self):
        parent,free,_=self.recipes();derive=mock.Mock(wraps=ident._derive)
        with mock.patch.object(ident,'_derive',derive),mock.patch.object(compiled.float_ffn,'_derive',derive):
            self.call(parent);a=json.loads(parent.read_text());data=Path(a['calibration_cases'][0]['trace_file']+'.data.bin');st=data.stat();blob=bytearray(data.read_bytes());blob[-1]^=1;data.write_bytes(blob);os.utime(data,ns=(st.st_atime_ns,st.st_mtime_ns))
            with mock.patch.object(compiled,'_head_proof',side_effect=AssertionError('must not reach math')):
                with self.assertRaisesRegex(ValueError,'changed'):self.call(free,output=self.root/'stale-parent.json')
            self.assertEqual(derive.call_count,1);self.assertFalse((self.root/'stale-parent.json').exists())

    def test_current_root_policy_is_applied_to_every_borrowed_parent_dependency(self):
        parent,_,_=self.recipes();self.call(parent);a=json.loads(parent.read_text());denied=Path(a['calibration_cases'][0]['trace_file']+'.data.bin')
        data=json.loads(ident._proof_get(ident._proof_key(parent,sha(parent))))
        def restricted(path):
            p=self.allowed(path)
            if p==denied:raise ValueError('root denied')
            return p
        with self.assertRaisesRegex(ValueError,'root denied'):
            ident._reuse_parent_proof(parent,data['bindings'][str(parent)],self.source,data['certificate'],restricted)

    def test_borrowed_parent_dependencies_stay_bound_until_atomic_child_publication(self):
        parent,free,_=self.recipes();self.call(parent)
        # A conservative extra witness in a trusted parent proof exercises
        # propagation beyond the dependencies the child already enumerates.
        key=ident._proof_key(parent,sha(parent));data=json.loads(ident._proof_get(key));witness=self.root/'parent-witness.txt';witness.write_text('bound')
        alias=self.root/'parent-witness-alias.txt';alias.symlink_to(witness)
        data['bindings'].update(_bindings([witness]));data['sizes'][str(witness)]=witness.stat().st_size;data['resolutions'].append([str(alias),str(witness),False])
        ident._proof_put(key,json.dumps(data).encode());out=self.root/'no-late-parent.json';publish=ident._publish
        def mutate(*args):witness.write_text('changed');return publish(*args)
        with mock.patch.object(ident,'_publish',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'changed'):self.call(free,output=out)
        self.assertFalse(out.exists());self.assertFalse(list(self.root.glob('.no-late-parent.json.*.tmp')))

    def test_reuse_parent_result_cannot_be_mutated_through_returned_child_report(self):
        parent,free,scale=self.recipes();self.call(parent);cold=self.call(free)
        self.assertTrue(cold['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])
        cold['file_bindings'].clear();cold['compiled_verification']['parent_exact_recomputation_verified']=False
        next_child=self.call(scale);self.assertTrue(next_child['compiled_verification']['parent_exact_recomputation_verified'])
        self.assertTrue(next_child['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])

    def test_compiled_first_seeds_parent_for_next_compiled_and_legacy_without_child_dependencies(self):
        parent,free,scale=self.recipes();derive=mock.Mock(wraps=ident._derive)
        with mock.patch.object(ident,'_derive',derive),mock.patch.object(compiled.float_ffn,'_derive',derive):
            first=self.call(free);self.assertEqual(derive.call_count,1)
            self.assertFalse(first['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])
            second=self.call(scale);self.assertEqual(derive.call_count,1)
            self.assertTrue(second['compiled_verification']['parent_exact_proof_reused_on_compiled_cache_miss'])
            # Changing the child or its plan must NOT invalidate a legitimate
            # independent parent proof created during its verification.
            plan=Path(json.loads(free.read_text())['direction_plan_file']);plan.write_text(plan.read_text()+' ');free.write_text(free.read_text()+' ')
            legacy=self.call(parent);self.assertTrue(legacy['verification_cache']['hit']);self.assertEqual(derive.call_count,1)
            self.assertNotIn(str(free),legacy['file_bindings']);self.assertNotIn(str(plan),legacy['file_bindings'])
            full=self.call(parent,reuse_verified_receipt=False);self.assertEqual(derive.call_count,2)
            self.assertEqual(legacy['geometry'],full['geometry'])

    def test_changed_vector_collector_invalidates_a_parent_seeded_by_compiled_verification(self):
        parent,free,_=self.recipes();self.call(free)
        with mock.patch.object(compiled,'_source_points',wraps=compiled._source_points),mock.patch.object(ident,'_derive',wraps=ident._derive) as derive:
            # Even a legacy request must not reuse vectors supplied under a
            # different collector identity by a previous compiled request.
            report=self.call(parent);self.assertFalse(report['verification_cache']['hit']);self.assertEqual(derive.call_count,1)
