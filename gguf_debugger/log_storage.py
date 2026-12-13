"""Bound completed diagnostic logs by allocated bytes without removing content."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .merge import _sha256
from .provenance import source_stat


def bound_log_storage(file,max_allocated_bytes=65536,max_logical_bytes=4*1024**2):
    path=Path(file).resolve(strict=True);before=path.stat()
    if not path.is_file() or before.st_size>max_logical_bytes:
        raise ValueError("Completed diagnostic log exceeds its logical byte safety cap")
    digest=_sha256(path);stamp=source_stat(path);method="existing allocation"
    if before.st_blocks*512>max_allocated_bytes:
        if sys.platform!="darwin":raise NotImplementedError("Bounded lossless log storage requires Darwin filesystem compression")
        with tempfile.TemporaryDirectory(prefix=".log-storage-",dir=path.parent) as temporary:
            output=Path(temporary)/path.name
            subprocess.run(["/usr/bin/ditto","--hfsCompression",str(path),str(output)],check=True,capture_output=True)
            if (output.stat().st_size!=before.st_size or _sha256(output)!=digest or source_stat(path)!=stamp):
                raise ValueError("Diagnostic log changed during lossless compression")
            if output.stat().st_blocks*512>max_allocated_bytes:
                raise ValueError("Lossless log still exceeds its allocated byte budget")
            os.replace(output,path);method="Darwin lossless filesystem compression"
    if _sha256(path)!=digest:raise RuntimeError("Published log no longer matches its original logical SHA256")
    return {"file":str(path),"logical_bytes":path.stat().st_size,"sha256":digest,
        "allocated_bytes_before":before.st_blocks*512,"allocated_bytes":path.stat().st_blocks*512,
        "max_allocated_bytes":max_allocated_bytes,"max_logical_bytes":max_logical_bytes,
        "method":method,"logical_content_unchanged":True}
