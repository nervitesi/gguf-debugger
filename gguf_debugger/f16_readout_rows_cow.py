"""Darwin clonefile-backed ordinary GGUF writer with independent source inode."""
import ctypes,errno,os,shutil,sys,tempfile
from pathlib import Path
from .reader import GGUF
from .last_ffn import sha
from .provenance import source_stat
from .f16_readout_row import _digest
from .f16_readout_rows import _patches,preview_f16_readout_rows


def _clone(source,destination):
    if sys.platform!='darwin':raise ValueError('Darwin clonefile required; no full-copy fallback')
    api=ctypes.CDLL(None,use_errno=True).clonefile
    api.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_int];api.restype=ctypes.c_int
    if api(os.fsencode(source),os.fsencode(destination),0):
        code=ctypes.get_errno();raise OSError(code,os.strerror(code))


def export_cow_f16_readout_rows(source,output,*,source_sha256,rows,expected_sha256,pre_publish=None):
    source=Path(source).resolve(strict=True);digest=_digest(source_sha256);expected=_digest(expected_sha256)
    output=Path(output).absolute();output=output.parent.resolve(strict=True)/output.name
    if output==source:raise ValueError('Source overwrite forbidden')
    if output.exists() or output.is_symlink():raise FileExistsError('Destination exists')
    stamp=source_stat(source)
    if sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source SHA/stat changed')
    with GGUF(source) as model:patches,reports=_patches(model,rows);size=model.size_bytes
    reserve=1024**3+64*1024**2+sum(len(raw) for _,raw in patches)*8
    free_before=shutil.disk_usage(output.parent).free
    if free_before<reserve:raise ValueError('COW write requires1GiB+64MiB reserve and bounded patch overhead')
    # Destination is published ONLY after every validation, never by replacing it.
    with tempfile.TemporaryDirectory(prefix='.gguf-cow-',dir=output.parent) as private:
        temporary=Path(private)/'candidate.gguf';_clone(source,temporary)
        clone=temporary.stat()
        if not temporary.is_file() or (clone.st_dev,clone.st_ino)==(stamp['device'],stamp['inode']) or clone.st_nlink!=1 or clone.st_size!=size:
            raise ValueError('Clone must be a distinct same-size independent inode')
        if sha(temporary)!=digest or source_stat(source)!=stamp:raise ValueError('Initial clone/source identity differs')
        with temporary.open('r+b') as handle:
            for offset,raw in patches:
                handle.seek(offset)
                if handle.write(raw)!=len(raw):raise OSError(errno.EIO,'Short patch write')
            handle.flush();os.fsync(handle.fileno())
        with GGUF(temporary) as candidate:
            if not candidate.validate()['complete'] or candidate.size_bytes!=size:raise ValueError('Cloned GGUF structural validation failed')
        if pre_publish:pre_publish()
        current=temporary.stat()
        if (current.st_dev,current.st_ino)!=(clone.st_dev,clone.st_ino) or current.st_nlink!=1:
            raise ValueError('Private cloned inode changed before publication')
        if sha(temporary)!=expected:raise ValueError('Cloned output SHA differs from frozen preview')
        if source_stat(source)!=stamp or sha(source)!=digest or source_stat(source)!=stamp:raise ValueError('Source changed before publication')
        # This links only the NEW private cloned inode, never the source inode.
        os.link(temporary,output)
    return {'method':'Darwin_clonefile_atomic_multiple_F16_output_rows_v148','source':str(source),'source_sha256':digest,'sha256':expected,'bytes':size,
      'rows':reports,'row_count':len(reports),'changed_bytes':sum(r['changed_bytes'] for r in reports),'changed_cells':sum(r['changed_cells'] for r in reports),
      'source_stat_at_validation':stamp,'source_inode_shared_with_output':False,'source_hardlinked':False,'full_copy_fallback':False,'all_other_bytes_unchanged':True,
      'input_embeddings_and_metadata_unchanged':True,'output_dtype':'F16','new_model_written':True,'weight_fit_performed':False,'native_effect_verified':False,'full_answer_correctness_verified':False,
      'reserve_bytes':reserve,'filesystem_free_before':free_before,'filesystem_free_after':shutil.disk_usage(output.parent).free,
      'storage_scope':'Clone-capable Darwin filesystem required; no full-copy fallback. Initial data blocks shared by filesystem; writes private. Global free counters are not a physical allocation benchmark. ENOSPC can still occur and prevents publication. Published file is an ordinary independent GGUF.'}


def serve(root,work):
    import uuid
    from typing import Any
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    root=Path(root).resolve(strict=True);work=Path(work).resolve()
    if not root.is_dir() or not work.is_relative_to(root):raise ValueError('Work must be inside configured root')
    work.mkdir(parents=True,exist_ok=True)
    def allowed(file):
        path=Path(file).expanduser().resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):raise ValueError('Source outside configured root')
        return path
    server=FastMCP('gguf-debugger-COW-F16-readout-experimental')
    @server.tool(annotations=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False))
    def model_preview_cow_f16_output_rows(file:str,source_sha256:str,rows:list[dict[str,Any]])->dict[str,Any]:
        """Preview ordinary GGUF whole SHA for1..64 exactF16 output-row patches; no write/fit/inference. Same preview as stream writer. COW export separately requires Darwin clonefile-capable filesystem."""
        return preview_f16_readout_rows(allowed(file),source_sha256=source_sha256,rows=rows)
    @server.tool(annotations=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
    def model_export_cow_f16_output_rows(file:str,source_sha256:str,rows:list[dict[str,Any]],expected_sha256:str)->dict[str,Any]:
        """Atomic fresh UUID ordinary GGUF using Darwin clonefile and1..64 exactF16 output rows. Whole-source/per-row/previewSHA and1GiB+64MiB reserve required. Source inode/stat/SHA preserved;source not hardlinked;no full-copy fallback. All validations precede no-overwrite publication;ENOSPC cleans private clone. No fit/native/full-answer guarantee."""
        output=work/(uuid.uuid4().hex+'-COW-F16-output-rows.gguf')
        return {**export_cow_f16_readout_rows(allowed(file),output,source_sha256=source_sha256,rows=rows,expected_sha256=expected_sha256),'file':str(output)}
    server.run(transport='stdio')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--work',required=True);a=parser.parse_args();serve(a.root,a.work)
