"""Real CPU/Metal logits,exact deferred source pointers,caps and actual MCP tools."""
import asyncio
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_moe
from gguf_debugger.coverage import plan_path_model
from gguf_debugger.jobs import native_command,TraceJobs
from gguf_debugger.logits import compare_observation
from gguf_debugger.provenance import source_stat
from gguf_debugger.traces import iter_events

NATIVE=os.environ.get('GGUF_DEBUG_NATIVE')


class DeferredArgumentTests(unittest.TestCase):
    def test_mode_scope_is_validated_before_execution(self):
        args=('/usr/bin/true','/tmp/unused-model.gguf','A','/tmp/unused-trace.jsonl')
        for options in ({'defer_routing_capture':'yes'},{'defer_routing_capture':True,'compact_path':True},
                        {'defer_routing_capture':True,'audit_routing':True},{'defer_routing_capture':True,'require_path_guard':True},
                        {'defer_routing_capture':True,'adapters':['unused.gguf']}):
            with self.assertRaises(ValueError):native_command(*args,**options)
        with tempfile.TemporaryDirectory() as temporary:
            jobs=TraceJobs('/usr/bin/true',temporary)
            with patch('gguf_debugger.jobs.subprocess.Popen') as popen:
                with self.assertRaisesRegex(ValueError,'passive'):jobs.start('/tmp/unused.gguf','A',interactive=True,defer_routing_capture=True)
                popen.assert_not_called()
            jobs.close()


@unittest.skipUnless(NATIVE,'Build native collectors and set GGUF_DEBUG_NATIVE')
class DeferredRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.native=Path(NATIVE).resolve();self.deferred=self.native.with_name('gguf-trace-deferred')
        if not self.deferred.is_file():self.skipTest('Build gguf-trace-deferred')
        self.model=write_tiny_moe(self.root/'moe.gguf',nonzero_ffn=True,nonzero_attention=True,experts_used=2,layers=2,vary_embeddings=True)

    def run_native(self,backend,tracing,max_events=128,suffix=''):
        trace=self.root/f'{backend}-{tracing}-{max_events}{suffix}.jsonl'
        command=native_command(str(self.native),self.model,'Hello',trace,n_predict=0,ctx_size=128,gpu_layers=0 if backend=='cpu' else 99,
            filters=['ffn_moe_topk-'],max_events=max_events,max_tensor_bytes=65536,max_total_bytes=262144,save_tensor_data=tracing,
            no_trace=not tracing,replay_token_ids=[3,4],defer_routing_capture=True)
        self.assertEqual(command[0],str(self.deferred));self.assertEqual(command.count('--defer-routes'),1)
        result=subprocess.run([*command,'--save-logits'],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr);return trace

    def verify_routes(self,trace,count):
        events=list(iter_events(trace));run=events[0];summary=events[-1];routes=[e for e in events if e['event']=='tensor']
        self.assertTrue(run['defer_routing_capture']);self.assertEqual(run['routing_capture_timing'],'after_first_expert_matmul')
        self.assertEqual(len(routes),count);self.assertEqual(summary['deferred_routing_queued'],count);self.assertEqual(summary['deferred_routing_captured'],count);self.assertEqual(summary['deferred_routing_unresolved'],0)
        for event in routes:
            self.assertEqual(event['capture_timing'],'after_first_expert_matmul');self.assertEqual(event['observation_trigger']['op'],'MUL_MAT_ID')
            self.assertEqual(event['tensor_id'],event['observation_trigger_route_source_id']);self.assertFalse(event['capture_partial'])
            self.assertNotIn('down',event['observation_trigger']['name']);self.assertIn(event['buffer_backend'],('CPU','MTL0'))
            with Path(str(trace)+'.data.bin').open('rb') as file:file.seek(event['data_offset_bytes']);raw=file.read(event['captured_bytes'])
            ids=struct.unpack('<'+str(len(raw)//4)+'i',raw);self.assertTrue(all(0<=v<3 for v in ids));self.assertTrue(all(len(set(ids[i:i+2]))==2 for i in range(0,len(ids),2)))
        return summary

    def test_cpu_logits_are_exact_and_every_route_is_read_at_its_first_consumer(self):
        stamp=source_stat(self.model);control=self.run_native('cpu',False);observed=self.run_native('cpu',True)
        self.verify_routes(observed,6);comparison=compare_observation(observed,control)
        self.assertEqual(comparison['max_abs'],0);self.assertTrue(comparison['all_argmax_identical']);self.assertEqual(len(comparison['rows']),3);self.assertEqual(source_stat(self.model),stamp)
        events=list(iter_events(control));events[0]['defer_routing_capture']=False;control.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaisesRegex(ValueError,'configuration'):compare_observation(observed,control)

    def test_metal_logits_match_the_real_unobserved_execution(self):
        control=self.run_native('metal',False);observed=self.run_native('metal',True);self.verify_routes(observed,6)
        result=compare_observation(observed,control);self.assertLessEqual(result['max_abs'],1e-5);self.assertTrue(result['all_argmax_identical'])
        for trace in (control,observed):
            measurement=next(e for e in iter_events(trace) if e['event']=='measurement')
            self.assertTrue(any(b['type'].startswith('MTL0') and b['model_bytes']>0 for b in measurement['runtime_buffers']))

    def test_event_cap_never_leaves_pending_ids_and_incomplete_coverage_is_rejected(self):
        trace=self.run_native('cpu',True,max_events=1);summary=self.verify_routes(trace,1)
        self.assertGreater(summary['requests_skipped_by_event_cap'],0)
        with self.assertRaisesRegex(ValueError,'complete prefill'):plan_path_model([trace],self.model)

    def test_native_incompatible_interactive_mode_is_rejected_before_loading(self):
        result=subprocess.run([str(self.deferred),'--model','/tmp/unused.gguf','--defer-routes','--interactive'],capture_output=True,text=True,timeout=10)
        self.assertNotEqual(result.returncode,0);self.assertIn('passive original-layout',result.stderr)

    def test_exact_pointer_and_epoch_lifetime_native_checks(self):
        binary=self.native.with_name('gguf-deferred-route-test')
        self.assertTrue(binary.is_file(),'Build gguf-deferred-route-test')
        result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10);self.assertEqual(result.returncode,0,result.stderr)

    def test_real_mcp_selects_the_separate_collector_for_both_observer_and_control(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def check():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root/'mcp'),'--native',str(self.native)],env={'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();ids=[]
                    for tracing in (False,True):
                        result=await session.call_tool('trace_start',{'file':str(self.model),'prompt':'Hello','n_predict':0,'replay_token_ids':[3,4],
                            'save_logits':True,'save_tensor_data':tracing,'no_trace':not tracing,'filters':['ffn_moe_topk-'],'defer_routing_capture':True})
                        self.assertFalse(result.isError,result.content);state=result.structuredContent or json.loads(result.content[0].text);ids.append(state['job_id'])
                        while state['state']=='running':
                            await asyncio.sleep(.01);result=await session.call_tool('job_status',{'job_id':state['job_id']});self.assertFalse(result.isError,result.content);state=result.structuredContent or json.loads(result.content[0].text)
                        self.assertEqual(state['state'],'completed',state)
                        if tracing:self.verify_routes(Path(state['trace_path']),6)
                    result=await session.call_tool('debug_compare_observation',{'observed_job_id':ids[1],'control_job_id':ids[0]});self.assertFalse(result.isError,result.content)
                    comparison=result.structuredContent or json.loads(result.content[0].text);self.assertEqual(comparison['max_abs'],0);self.assertTrue(comparison['all_argmax_identical'])
        asyncio.run(check())
