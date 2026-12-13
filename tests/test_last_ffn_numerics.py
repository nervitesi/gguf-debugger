import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import unittest

import test_last_ffn as fixtures
from gguf_debugger.last_ffn_numerics import compare_last_ffn_numerics
from gguf_debugger.provenance import source_stat


class LastFFNNumericTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.LastFFNTests('test_internal_response_and_protected_prefix_with_active_branches')
        self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.root=self.fixture.root;self.trace=self.fixture.edit;self.allowed=self.fixture.allowed

    def test_complete_f32_path_and_selected_vs_full_coverage(self):
        partial=compare_last_ffn_numerics(self.trace,self.allowed)
        self.assertFalse(partial['full_vocabulary_checked']);self.assertLess(partial['readout_rows_evaluated'],260)
        full=compare_last_ffn_numerics(self.trace,self.allowed,full_readout=True)
        self.assertTrue(full['full_vocabulary_checked']);self.assertTrue(full['nominal_reconstruction_within_0_001'])
        self.assertFalse(full['weights_modified']);self.assertFalse(full['readout_tied_to_embedding'])

    def test_malformed_rows_and_graph_links_fail(self):
        for rows in ([2,2],[-1],['2'],[True]):
            with self.assertRaises(ValueError):compare_last_ffn_numerics(self.trace,self.allowed,readout_rows=rows)
        with self.assertRaises(ValueError):compare_last_ffn_numerics(self.trace,self.allowed,readout_rows=[2],full_readout=True)
        rows=[json.loads(s) for s in self.trace.read_text().splitlines()]
        next(e for e in rows if e.get('name')=='ffn_out-0')['sources'][1]['tensor_id']=99
        self.trace.write_text(''.join(json.dumps(e)+'\n' for e in rows))
        with self.assertRaisesRegex(ValueError,'dependency'):compare_last_ffn_numerics(self.trace,self.allowed)

    def test_actual_mcp_readonly_numeric_tool(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(self.root),'--work',str(self.root)],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();r=await session.call_tool('trace_compare_last_ffn_numerics',{'trace_file':str(self.trace),'full_readout':True})
                    self.assertFalse(r.isError,r.content);self.assertTrue(r.structuredContent['full_vocabulary_checked']);self.assertFalse(r.structuredContent['model_execution_started'])
        asyncio.run(run())
