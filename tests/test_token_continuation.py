import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import struct
import time
import unittest
from unittest import mock

from fixture_gguf import write_tiny_llama
from gguf_debugger.jobs import TraceJobs
from gguf_debugger.token_continuation import TokenContinuations,verify_recording

NATIVE=os.environ.get('GGUF_DEBUG_NATIVE')


class ContinuationValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.model=write_tiny_llama(self.root/'model.gguf');self.jobs=TraceJobs(None,self.root/'work');self.service=TokenContinuations(self.jobs)

    def test_bounds_are_rejected_without_jobs(self):
        cases=[{'token_prefix':[True]},{'token_prefix':[-1]},{'token_prefix':[3]*65},{'max_suffix_tokens':0},{'max_suffix_tokens':65},{'max_suffix_tokens':True},{'ctx_size':8},{'tracing':1},{'timeout_seconds':601},{'request_id':'a/b'},{'request_id':''},{'prompt':''}]
        for case in cases:
            args={'model':self.model,'prompt':'Hello','token_prefix':[3],'request_id':'one'}|case
            with self.subTest(case=case),self.assertRaises(ValueError):self.service.start(**args)
        self.assertEqual(self.jobs.jobs,{})

    def test_terminal_and_out_of_vocabulary_prefix_rejected_before_start(self):
        for prefix in ([2],[260]):
            with self.subTest(prefix=prefix),self.assertRaisesRegex(ValueError,'inside vocabulary and nonterminal'):self.service.start(self.model,'Hello',prefix,'one')
        self.assertEqual(self.jobs.jobs,{})

    def test_combined_logit_budget_is_checked_before_start(self):
        fake=mock.MagicMock();fake.__enter__.return_value=fake;fake._meta_scalar.side_effect=lambda k:{'general.architecture':'llama','llama.block_count':1,'tokenizer.ggml.eos_token_id':2}.get(k);fake._meta_by_key={'tokenizer.ggml.tokens':{'value':{'length':262144}}};fake.validate.return_value={'complete':True}
        with mock.patch('gguf_debugger.token_continuation.GGUF',return_value=fake):
            with self.assertRaisesRegex(ValueError,'logits would exceed64MiB'):self.service.start(self.model,'Hello',[3]*64,'large',max_suffix_tokens=64,ctx_size=256)
        self.assertEqual(self.jobs.jobs,{})

    def test_cancel_of_exited_child_tolerates_broken_input_close(self):
        process=mock.Mock();process.poll.return_value=1;process.stdin.close.side_effect=BrokenPipeError('child already exited')
        self.jobs.jobs['failed']={'process':process,'trace':self.root/'failed.jsonl','log':self.root/'failed.log','started':time.monotonic(),'stop_reason':None,'interactive':True,'ready':None,'last_command_pause':-1}
        state=self.jobs.cancel('failed');self.assertEqual(state['state'],'failed');process.stdin.close.assert_called_once()

    def test_missing_native_does_not_create_job(self):
        with self.assertRaisesRegex(ValueError,'Native tracer'):self.service.start(self.model,'Hello',[3],'one')
        self.assertEqual(self.jobs.jobs,{})

    def test_disk_preflight_covers_all_artifacts_and_reserve(self):
        with mock.patch('gguf_debugger.token_continuation.shutil.disk_usage',return_value=type('Usage',(),{'free':160*1024**2})()):
            with self.assertRaisesRegex(ValueError,'all continuation artifacts'):self.service.start(self.model,'Hello',[3],'one')
        self.assertEqual(self.jobs.jobs,{})


@unittest.skipUnless(NATIVE,'Set GGUF_DEBUG_NATIVE for actual continuation inference')
class NativeContinuationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.model=write_tiny_llama(self.root/'model.gguf');self.jobs=TraceJobs(NATIVE,self.root/'work');self.addCleanup(self.jobs.close);self.service=TokenContinuations(self.jobs)

    def done(self,state):
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            current=self.jobs.status(state['job_id'])
            if current['continuation']['state'] in ('completed','failed','cancelled'):return current
            time.sleep(.01)
        self.fail('Continuation did not reach a verified terminal state')

    def start(self,**kwargs):return self.service.start(self.model,'Hello',[3,76],'one',max_suffix_tokens=3,ctx_size=128,timeout_seconds=20,**kwargs)

    def test_forced_prefix_then_greedy_suffix_in_one_context(self):
        state=self.done(self.start());self.assertEqual(state['continuation']['state'],'completed',state)
        report=json.loads(Path(state['continuation']['receipt_file']).read_text());self.assertEqual(report['forced_prefix_token_ids'],[3,76]);self.assertTrue(report['single_native_context']);self.assertFalse(report['prompt_text_extended']);self.assertEqual(report['submitted_command_count'],len(report['token_evidence']));self.assertTrue(all(t['selection']=='greedy' for t in report['token_evidence'][2:]));self.assertEqual(report['native_command'][report['native_command'].index('--prompt')+1],'Hello')
        self.assertEqual(len(self.jobs.jobs),1);self.assertFalse(report['model_files_modified'])

    def test_untraced_control_has_no_tensor_sidecar(self):
        state=self.done(self.start(tracing=False));self.assertEqual(state['continuation']['state'],'completed',state)
        report=json.loads(Path(state['continuation']['receipt_file']).read_text());self.assertFalse(Path(report['trace_file']+'.data.bin').exists());self.assertTrue(report['greedy_suffix_verified'])

    def test_observer_pair_matches_every_interactive_logit_including_final_row(self):
        from gguf_debugger.logits import compare_observation
        off=self.done(self.service.start(self.model,'Hello',[3,76],'off',max_suffix_tokens=3,ctx_size=128,tracing=False,timeout_seconds=20));on=self.done(self.service.start(self.model,'Hello',[3,76],'on',max_suffix_tokens=3,ctx_size=128,tracing=True,timeout_seconds=20))
        self.assertEqual(off['continuation']['state'],'completed',off);self.assertEqual(on['continuation']['state'],'completed',on);comparison=compare_observation(on['trace_path'],off['trace_path']);self.assertEqual(comparison['max_abs'],0.);self.assertTrue(comparison['all_argmax_identical'])

    def test_request_retry_is_one_job_before_and_after_completion(self):
        first=self.start();again=self.start();self.assertEqual(first['job_id'],again['job_id']);self.assertTrue(again['continuation_retry']);done=self.done(first);self.assertEqual(done['continuation']['state'],'completed',done);last=self.start();self.assertEqual(last['job_id'],first['job_id']);self.assertTrue(last['continuation_retry']);self.assertEqual(len(self.jobs.jobs),1)
        with self.assertRaisesRegex(ValueError,'different/changed inputs'):self.service.start(self.model,'Hello',[3],'one',max_suffix_tokens=3,ctx_size=128,timeout_seconds=20)

    def test_managed_commands_reject_external_step_without_consuming_pause(self):
        state=self.start()
        with self.assertRaisesRegex(ValueError,'managed continuation'):self.jobs.step(state['job_id'],0,3)
        final=self.done(state);self.assertEqual(final['continuation']['state'],'completed',final)

    def test_cancel_releases_native_and_cannot_publish_verified_success(self):
        state=self.service.start(self.model,'Hello',[3]*64,'cancel',max_suffix_tokens=64,ctx_size=256,timeout_seconds=20);self.jobs.cancel(state['job_id']);final=self.done(state);self.assertEqual(final['continuation']['state'],'cancelled',final);self.assertIsNotNone(self.jobs._job(state['job_id'])['process'].poll());self.assertNotIn('receipt_file',final['continuation'])

    def test_empty_prefix_supported_as_greedy_control(self):
        state=self.done(self.service.start(self.model,'Hello',[],'empty',max_suffix_tokens=2,ctx_size=128,timeout_seconds=20));self.assertEqual(state['continuation']['state'],'completed',state);report=json.loads(Path(state['continuation']['receipt_file']).read_text());self.assertEqual(report['forced_prefix_token_ids'],[]);self.assertTrue(all(t['selection']=='greedy' for t in report['token_evidence']))

    def test_posthoc_non_greedy_suffix_and_prefix_tampering_are_refused(self):
        state=self.done(self.start());self.assertEqual(state['continuation']['state'],'completed',state);report=json.loads(Path(state['continuation']['receipt_file']).read_text());path=Path(report['trace_file']);events=[json.loads(v) for v in path.read_text().splitlines()];original=path.read_text();next(e for e in events if e['event']=='token')['selection']='greedy';path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'forced prefix'):verify_recording(path,report['request'],report['source'])
        path.write_text(original);events=[json.loads(v) for v in path.read_text().splitlines()];[e for e in events if e['event']=='token'][2]['selection']='forced';path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'suffix contains a forced'):verify_recording(path,report['request'],report['source'])

    def test_consumed_managed_pause_cannot_be_reused_through_external_cache_retry(self):
        first=self.done(self.start());self.assertEqual(first['continuation']['state'],'completed',first)
        with self.assertRaisesRegex(ValueError,'managed continuation'):self.jobs.step(first['job_id'],0,3)
        self.assertEqual(self.jobs.status(first['job_id'])['continuation']['commands_submitted'],first['continuation']['commands_submitted'])

    def test_completed_request_retry_rejects_changed_source_even_with_restored_mtime(self):
        first=self.done(self.start());self.assertEqual(first['continuation']['state'],'completed',first);stamp=self.model.stat()
        with self.model.open('r+b') as f:f.seek(-4,2);f.write(struct.pack('<f',.25))
        os.utime(self.model,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'different/changed inputs'):self.start()
        self.assertEqual(len(self.jobs.jobs),1)

    def test_cancel_after_verification_before_atomic_commit_cannot_publish(self):
        import gguf_debugger.token_continuation as module
        entered=threading.Event();release=threading.Event();publish=module._publish
        def blocked(path,report,verify,commit):
            def checked():verify();entered.set();release.wait(10)
            return publish(path,report,checked,commit)
        with mock.patch.object(module,'_publish',side_effect=blocked):
            state=self.start();self.assertTrue(entered.wait(10));self.jobs.cancel(state['job_id']);release.set();done=self.done(state)
        self.assertEqual(done['continuation']['state'],'cancelled',done);self.assertFalse(list(self.jobs.work.glob('*-token-continuation.json')));self.assertFalse(list(self.jobs.work.glob('.*.tmp')))

    def test_unused_final_row_is_also_checked_for_nonfinite_logits(self):
        state=self.done(self.start());self.assertEqual(state['continuation']['state'],'completed',state);report=json.loads(Path(state['continuation']['receipt_file']).read_text());self.assertTrue(report['unused_final_row']);data=Path(report['trace_file']+'.logits.bin')
        with data.open('r+b') as f:f.seek(-4,2);f.write(struct.pack('<f',float('nan')))
        with self.assertRaisesRegex(ValueError,'nonfinite logits'):verify_recording(report['trace_file'],report['request'],report['source'])

    def test_prefix_input_list_is_frozen_against_caller_mutation(self):
        prefix=[3,76];state=self.service.start(self.model,'Hello',prefix,'mutable',max_suffix_tokens=3,ctx_size=128,timeout_seconds=20);prefix.append(2);done=self.done(state);self.assertEqual(done['continuation']['state'],'completed',done);report=json.loads(Path(done['continuation']['receipt_file']).read_text());self.assertEqual(report['forced_prefix_token_ids'],[3,76])

    def test_completed_retry_rejects_changed_receipt_without_new_inference(self):
        first=self.done(self.start());self.assertEqual(first['continuation']['state'],'completed',first);Path(first['continuation']['receipt_file']).write_text('{}')
        with self.assertRaisesRegex(ValueError,'Cached continuation receipt changed'):self.start()
        self.assertEqual(len(self.jobs.jobs),1)

    def test_snapshot_changed_after_last_row_read_cannot_be_rebound_as_verified(self):
        import gguf_debugger.token_continuation as module
        state=self.done(self.start());self.assertEqual(state['continuation']['state'],'completed',state);report=json.loads(Path(state['continuation']['receipt_file']).read_text());data=Path(report['trace_file']+'.logits.bin');reader=module._read_row
        def changed(handle,*args):
            result=reader(handle,*args)
            if handle.tell()==data.stat().st_size:
                with data.open('r+b') as f:f.seek(-4,2);f.write(struct.pack('<f',.125))
            return result
        with mock.patch.object(module,'_read_row',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'snapshot changed during verification'):verify_recording(report['trace_file'],report['request'],report['source'])

    def test_completed_native_closes_stdin_before_server_shutdown_and_keeps_retry(self):
        final=self.done(self.start());self.assertEqual(final['continuation']['state'],'completed',final);process=self.jobs._job(final['job_id'])['process'];deadline=time.monotonic()+2
        while not process.stdin.closed and time.monotonic()<deadline:time.sleep(.005)
        self.assertTrue(process.stdin.closed);again=self.start();self.assertEqual(again['job_id'],final['job_id']);self.assertTrue(again['continuation_retry']);self.assertEqual(len(self.jobs.jobs),1)

    def test_actual_MCP_start_poll_and_completed_retry(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'mcp'),'--native',NATIVE],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();args={'file':self.model.name,'prompt':'Hello','token_prefix':[3],'request_id':'mcp-one','max_suffix_tokens':2,'ctx_size':128,'timeout_seconds':20};first=await session.call_tool('model_continue_token_prefix',args);self.assertFalse(first.isError,first.content);job=first.structuredContent['job_id'];deadline=time.monotonic()+20
                    while time.monotonic()<deadline:
                        res=await session.call_tool('job_status',{'job_id':job});state=res.structuredContent
                        if state['continuation']['state'] in ('completed','failed','cancelled'):break
                        await asyncio.sleep(.02)
                    self.assertEqual(state['continuation']['state'],'completed',state);again=await session.call_tool('model_continue_token_prefix',args);self.assertFalse(again.isError,again.content);self.assertEqual(again.structuredContent['job_id'],job);self.assertTrue(again.structuredContent['continuation_retry'])
        asyncio.run(run())
