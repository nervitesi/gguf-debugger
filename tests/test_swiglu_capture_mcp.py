import asyncio,json,os
from pathlib import Path
import sys
import unittest
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
import test_swiglu_attribution as fixtures
from gguf_debugger import half_ffn,swiglu_attribution
from gguf_debugger.swiglu_capture_mcp import extended_attribution


class ExtendedCaptureTests(fixtures.SwiGLUAttributionTests):
    # Re-run the existing semantic guard tests against the isolated extended profile.
    def call(self,**kwargs):
        params={'before_trace_file':str(self.a),'after_trace_file':str(self.b),'frame_index':0,'token_a':0,'token_b':2,'allowed':self.allowed}
        return extended_attribution()(**(params|kwargs))

    def test_extended_bound_and_original_reader_unchanged(self):
        original_reader=half_ffn._recording;original_trajectory=half_ffn._trajectory;original_tool=swiglu_attribution.explain_swiglu_change
        fn=extended_attribution()
        for path in (self.a,self.b):
            side=Path(str(path)+'.data.bin')
            with side.open('ab') as stream:stream.write(bytes(1024**2+1-side.stat().st_size))
        # Padding is bounded unused payload; all selected tensor bytes remain original.
        with self.assertRaisesRegex(ValueError,'sidecars exceed'):original_reader(str(self.a),self.allowed)
        result=fn(str(self.a),str(self.b),0,0,2,self.allowed)
        self.assertTrue(result['native_before_after_execution_verified'])
        self.assertIs(half_ffn._recording,original_reader);self.assertIs(half_ffn._trajectory,original_trajectory);self.assertIs(swiglu_attribution.explain_swiglu_change,original_tool)
        with Path(str(self.a)+'.data.bin').open('ab') as stream:stream.write(bytes(1024**2))
        with self.assertRaisesRegex(ValueError,'sidecars exceed'):fn(str(self.a),str(self.b),0,0,2,self.allowed)

    def test_actual_experimental_stdio_profile(self):
        async def request():
            params=StdioServerParameters(command=sys.executable,args=['-B','-m','gguf_debugger.swiglu_capture_mcp','--root',str(self.root),'--work',str(self.root/'work')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            async with stdio_client(params) as (rd,wr):
                async with ClientSession(rd,wr) as session:
                    await session.initialize();names={t.name for t in (await session.list_tools()).tools};self.assertEqual(names,{'model_explain_swiglu_change_2mib'})
                    r=await session.call_tool('model_explain_swiglu_change_2mib',{'before_trace_file':str(self.a),'after_trace_file':str(self.b),'frame_index':0,'token_a':0,'token_b':2})
                    self.assertFalse(r.isError);result=r.structuredContent;self.assertTrue(result['native_before_after_execution_verified'])
                    self.assertEqual(json.loads(Path(result['recording_file']).read_text()),result)
        asyncio.run(request())
