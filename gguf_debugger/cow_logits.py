"""Lossless ordinary F32 logit copies backed by Darwin clonefile.

Neither input is modified. Callers must establish matching prediction histories;
byte identity outside declared token columns is necessary, not that provenance.
"""
import errno
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .f16_readout_row import _digest
from .f16_readout_rows_cow import _clone
from .last_ffn import sha
from .provenance import source_stat


def copy_cow_logits(raw, reference, output, *, raw_sha256, reference_sha256,
                    vocab_size, edited_token_ids, pre_publish=None):
    """Create a fresh, byte-exact full F32 file; never replace an input/output.

    At most 64 prediction rows, 64 MiB and 64 edited columns. No fallback if
    clonefile is unsupported. Every unedited float word must match bitwise,
    including signed zero. Both files must contain only finite F32 values.
    """
    if type(vocab_size) is not int or not 2 <= vocab_size <= 262144:
        raise ValueError('Bounded integer vocabulary required')
    ids = edited_token_ids
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 64
            or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Distinct bounded integer token IDs required')
    paths = [Path(p).resolve(strict=True) for p in (raw, reference)]
    raw, reference = paths
    if any(not p.is_file() for p in paths):
        raise ValueError('Regular input files required')
    output = Path(output).absolute()
    output = output.parent.resolve(strict=True) / output.name
    if output in paths:
        raise ValueError('Input overwrite forbidden')
    if output.exists() or output.is_symlink():
        raise FileExistsError('Destination exists')
    digests = [_digest(h) for h in (raw_sha256, reference_sha256)]
    stamps = [source_stat(p) for p in paths]
    size = raw.stat().st_size
    if (size != reference.stat().st_size or not 0 < size <= 64 * 1024**2
            or size % (4 * vocab_size) or size // (4 * vocab_size) > 64):
        raise ValueError('Same bounded complete F32 prediction rows required')
    rows = size // (4 * vocab_size)

    def validate_inputs():
        for path, digest, stamp in zip(paths, digests, stamps):
            if source_stat(path) != stamp or sha(path) != digest or source_stat(path) != stamp:
                raise ValueError('Input SHA/stat changed')

    validate_inputs()
    # Bound physical patch overhead conservatively: each four-byte word may
    # touch an independent 16 KiB block, with another block allowed for metadata.
    reserve = 1024**3 + 64 * 1024**2 + rows * len(ids) * 32768
    free_before = shutil.disk_usage(output.parent).free
    if free_before < reserve:
        raise ValueError('Require 1 GiB + 64 MiB reserve and bounded patch overhead')
    mask = np.ones(vocab_size, dtype=bool)
    mask[ids] = False
    patches = []
    with raw.open('rb') as actual, reference.open('rb') as baseline:
        for row in range(rows):
            a = actual.read(4 * vocab_size)
            b = baseline.read(4 * vocab_size)
            if len(a) != 4 * vocab_size or len(b) != len(a):
                raise ValueError('Short or changed input')
            aa, bb = (np.frombuffer(v, dtype='<f4') for v in (a, b))
            if not np.isfinite(aa).all() or not np.isfinite(bb).all():
                raise ValueError('All logits must be finite')
            aw, bw = (np.frombuffer(v, dtype='<u4') for v in (a, b))
            if not np.array_equal(aw[mask], bw[mask]):
                raise ValueError('Unedited logit words differ')
            for token in ids:
                if aw[token] != bw[token]:
                    patches.append(((row * vocab_size + token) * 4, a[token * 4:token * 4 + 4]))
    validate_inputs()
    with tempfile.TemporaryDirectory(prefix='.logits-cow-', dir=output.parent) as private:
        temporary = Path(private) / 'logits.bin'
        _clone(reference, temporary)
        inode = temporary.stat()
        if (inode.st_size != size or inode.st_nlink != 1
                or any((inode.st_dev, inode.st_ino) == (s['device'], s['inode']) for s in stamps)
                or sha(temporary) != digests[1]):
            raise ValueError('Require distinct independent byte-exact reference clone')
        with temporary.open('r+b') as handle:
            for offset, word in patches:
                handle.seek(offset)
                if handle.write(word) != 4:
                    raise OSError(errno.EIO, 'Short logit patch write')
            handle.flush()
            os.fsync(handle.fileno())
        if pre_publish:
            pre_publish()
        current = temporary.stat()
        if ((current.st_dev, current.st_ino) != (inode.st_dev, inode.st_ino)
                or current.st_nlink != 1 or current.st_size != size
                or sha(temporary) != digests[0]):
            raise ValueError('Cloned logits differ from full actual capture')
        validate_inputs()
        # Hardlink only the NEW private inode. Never link either input inode.
        os.link(temporary, output)
    return {'method': 'lossless_Darwin_COW_full_F32_logits_v153',
            'file': str(output), 'sha256': digests[0], 'bytes': size,
            'raw_file': str(raw), 'reference_file': str(reference),
            'raw_stat': stamps[0], 'reference_stat': stamps[1],
            'reference_sha256': digests[1], 'prediction_rows': rows,
            'vocab_size': vocab_size, 'edited_token_ids': sorted(ids),
            'patched_float_words': len(patches), 'full_byte_identity_verified': True,
            'unedited_words_bitwise_equal': True, 'full_copy_fallback': False,
            'inputs_modified': False, 'input_inode_shared': False,
            'matching_history_provenance_verified': False,
            'reserve_bytes': reserve, 'filesystem_free_before': free_before,
            'storage_scope': 'Ordinary full F32 bytes. Physical block sharing is filesystem-managed; no lossy codec. No claim that input histories or models match.'}
