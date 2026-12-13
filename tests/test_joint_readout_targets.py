import asyncio,copy,os,sys,unittest
from unittest.mock import patch
from gguf_debugger.joint_readout_targets import plan_joint_readout_targets as plan

class JointReadoutTargetsTests(unittest.TestCase):
    def args(self):
        return {'activations':[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],'desired_token_ids':[-1,3,8],'row_ids':[3,8],
          'selected_scores':[[0.,0.],[0.,2.],[3.,0.]],'unselected_max_scores':[1.,1.,1.]}
    def test_competes_with_other_edited_rows_and_unselected_maximum(self):
        args=self.args();old=copy.deepcopy(args);r=plan(**args)
        self.assertTrue(r['source_checks_pass']);self.assertEqual(r['factorizations'],1)
        self.assertEqual(r['requested_responses'],[[0.,0.],[3.1,0.],[0.,4.1]])
        self.assertGreaterEqual(r['minimum_joint_target_margin'],1.1-1e-6);self.assertEqual(args,old)
        self.assertFalse(r['supplied_scores_proven_from_model']);self.assertFalse(r['complete_reply_correctness_proven'])
    def test_unselected_vocabulary_winner_cannot_be_ignored(self):
        a=self.args();a['unselected_max_scores'][1]=9.;r=plan(**a)
        self.assertAlmostEqual(r['requested_responses'][1][0],10.1)
        self.assertFalse(r['source_checks_pass']);self.assertIsNone(r['delta_rows_f64']) # norm10 cap
    def test_single_target_and_already_satisfied_margin_do_not_invent_changes(self):
        r=plan([[1.,0.],[0.,1.]],[-1,7],[7],[[0.],[4.]],[1.,2.])
        self.assertTrue(r['source_checks_pass']);self.assertEqual(r['requested_responses'],[[0.],[0.]])
        self.assertEqual(r['delta_rows_f64'][0]['values'],[0.,0.])
    def test_conflicting_protected_target_is_rejected_without_weights(self):
        r=plan([[1.,0.],[1.,0.]],[-1,7],[7],[[0.],[0.]],[1.,1.])
        self.assertFalse(r['source_checks_pass']);self.assertFalse(r['linear_source_checks_pass']);self.assertIsNone(r['delta_rows_f64'])
    def test_final_joint_margin_failure_discards_even_a_linear_proposal(self):
        fake={'method':'test','source_checks_pass':True,'checks':{'finite':True},'delta_rows_f64':[{'row_id':7,'values':[0.,0.]}]}
        with patch('gguf_debugger.joint_readout_targets.solve_joint_readout_response',return_value=fake):
            r=plan([[1.,0.],[0.,1.]],[-1,7],[7],[[0.],[0.]],[1.,1.])
        self.assertTrue(r['linear_source_checks_pass']);self.assertFalse(r['source_checks_pass']);self.assertIsNone(r['delta_rows_f64'])
    def test_tied_target_is_never_accepted_via_margin_tolerance(self):
        fake={'method':'test','source_checks_pass':True,'checks':{'finite':True},'delta_rows_f64':[{'row_id':7,'values':[0.,0.]}]}
        with patch('gguf_debugger.joint_readout_targets.solve_joint_readout_response',return_value=fake):
            r=plan([[1.,0.],[0.,1.]],[-1,7],[7],[[0.],[0.]],[0.,0.],desired_margin=1e-8)
        self.assertFalse(r['checks']['all_joint_target_strict_winners']);self.assertIsNone(r['delta_rows_f64'])
    def test_invalid_labels_scores_shapes_types_and_margin_rejected(self):
        for change in ({'desired_token_ids':[-1,3,True]},{'row_ids':[8,3]},{'desired_token_ids':[3,3,8]},
          {'desired_token_ids':[-1,3,9]},{'selected_scores':[[0.]]},{'unselected_max_scores':[0.,float('nan'),0.]},
          {'activations':[[1.,0.,0.],[0.,1.,0.],[0.,0.,10**1000]]},{'desired_margin':True},{'desired_margin':0}):
            with self.subTest(change=change),self.assertRaises(ValueError):plan(**{**self.args(),**change})
    def test_actual_MCP_target_plan_and_strict_types(self):
        async def run():
            from mcp import ClientSession,StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.joint_readout_targets'],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as s:
                    await s.initialize();self.assertEqual([t.name for t in (await s.list_tools()).tools],['model_plan_joint_readout_targets'])
                    result=await s.call_tool('model_plan_joint_readout_targets',self.args());self.assertFalse(result.isError);self.assertTrue(result.structuredContent['source_checks_pass'])
                    for bad in ({'desired_token_ids':[-1,3,True]},{'unselected_max_scores':[1.,True,1.]}):
                        result=await s.call_tool('model_plan_joint_readout_targets',{**self.args(),**bad});self.assertTrue(result.isError)
        asyncio.run(run())
