"""Isolated experimental MCP: same SwiGLU attribution with 2MiB data sidecars.

The legacy half-FFN reader keeps its 1MiB limit. Exact source adaptation in
private namespaces changes ONE bound and rebinds its existing trajectory
reader and attribution function; no original module global is mutated.
Run python -m gguf_debugger.swiglu_capture_mcp --root ROOT --work WORK.
"""
import argparse
import inspect
from pathlib import Path
import uuid
from typing import Any
from . import half_ffn,swiglu_attribution


def extended_attribution():
    recording=inspect.getsource(half_ffn._recording)
    old='data.stat().st_size>1024**2';new='data.stat().st_size>2*1024**2'
    if recording.count(old)!=1:raise ValueError('Unsupported source reader; refuse implicit adaptation')
    reader_namespace=dict(vars(half_ffn))
    exec(compile(recording.replace(old,new),'<explicit-2MiB-SwiGLU-reader>','exec'),reader_namespace)
    exec(compile(inspect.getsource(half_ffn._trajectory),'<unchanged-SwiGLU-trajectory-private-reader>','exec'),reader_namespace)
    namespace={**vars(swiglu_attribution),'_recording':reader_namespace['_recording'],'_trajectory':reader_namespace['_trajectory']}
    exec(compile(inspect.getsource(swiglu_attribution.explain_swiglu_change),'<unchanged-SwiGLU-attribution-private-2MiB-reader>','exec'),namespace)
    return namespace['explain_swiglu_change']


def serve(root,work):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    root=Path(root).resolve(strict=True);work=Path(work).resolve();work.mkdir(parents=True,exist_ok=True)
    if not root.is_dir() or not work.is_relative_to(root):raise ValueError('Work must be inside model root')
    def allowed(file):
        path=Path(file).expanduser().resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):raise ValueError('Input outside configured root')
        return path
    tool=extended_attribution();server=FastMCP('gguf-debugger-swiglu-2MiB-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_explain_swiglu_change_2mib(before_trace_file:str,after_trace_file:str,frame_index:int,token_a:int,token_b:int,top_k:int=16)->dict[str,Any]:
        """Same paired-native gate/up/down attribution with data sidecars <=2MiB each (legacy1MiB unchanged). <=16 frames, <=16MiB full-logit sidecar. Original graph/isolation/incoming input/residual/stored-matrix/FULL-vocabulary .001/conservation/SHA guards retained. Atomic bounded report; no inference, edits, cache or fit. Experimental separate server, not a hot update to existing sessions."""
        return tool(before_trace_file,after_trace_file,frame_index,token_a,token_b,allowed,top_k=top_k,output=work/(uuid.uuid4().hex+'-swiglu-2mib.json'))
    server.run(transport='stdio')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);args=parser.parse_args();serve(args.root,args.work)
