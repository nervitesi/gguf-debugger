import unittest
from experiments.complete_readout_sources import select_original_rows


class SourceRoleTests(unittest.TestCase):
    def test_original_role_order_and_duplicates_retained(self):
        original=[{'trace':'a','frame':0},{'trace':'a','frame':0},{'trace':'b','frame':2}]
        covered=[{'original_row':i,'original_trace':'a','original_frame':0,'neutral_source_trace':'native-a','neutral_source_frame':0} for i in (0,1)]
        rows=select_original_rows(original,covered,{'b':'native-b'})
        self.assertEqual(len(rows),3);self.assertEqual(rows[0],rows[1]);self.assertEqual(rows[2],{'trace':'native-b','frame':2,'reused':False})

    def test_missing_protection_is_not_silently_dropped(self):
        with self.assertRaises(ValueError):select_original_rows([{'trace':'a','frame':1}],[],{})

    def test_wrong_original_ownership_or_duplicate_row_rejected(self):
        original=[{'trace':'a','frame':1}]
        covered=[{'original_row':0,'original_trace':'a','original_frame':1,'neutral_source_trace':'n','neutral_source_frame':1}]
        with self.assertRaises(ValueError):select_original_rows(original,covered*2,{})
        covered[0]['original_trace']='regression'
        with self.assertRaises(ValueError):select_original_rows(original,covered,{})


class IndependentSourceAuditTests(unittest.TestCase):
    def test_independent_audit_rejects_diagnostic_substitution(self):
        from experiments.audit_complete_readout_sources import check_role_ownership
        original=[{'trace':'old','frame':2}]
        rows=[{'original_row':0,'original_trace':'old','original_frame':2,'trace':'new','frame':2,'reused':False}]
        check_role_ownership(original,rows,[],{'old':'new'})
        rows[0]['trace']='diagnostic'
        with self.assertRaises(ValueError):check_role_ownership(original,rows,[],{'old':'new'})

    def test_independent_audit_preserves_duplicate_roles_and_order(self):
        from experiments.audit_complete_readout_sources import check_role_ownership
        original=[{'trace':'old','frame':2}]*2
        rows=[{'original_row':i,'original_trace':'old','original_frame':2,'trace':'new','frame':2,'reused':False} for i in (0,1)]
        check_role_ownership(original,rows,[],{'old':'new'})
        with self.assertRaises(ValueError):check_role_ownership(original,rows[:1],[],{'old':'new'})
        with self.assertRaises(ValueError):check_role_ownership(original,list(reversed(rows)),[],{'old':'new'})
