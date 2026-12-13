"""Publish an existing source-certified compiled recipe without fitting weights."""
import hashlib
import json
from pathlib import Path

from .compiled_ffn_proof import METHODS
from .ffn_identifiability import _explain_ffn_identifiability, _verify_resolutions
from .mixed_ffn import export_mixed_ffn_values
from .provenance import source_stat


def export_compiled_ffn(recording_file, output, allowed, *, reuse_verified_receipt=True):
    output=Path(output).absolute()
    if output.exists() or output.is_symlink():raise FileExistsError('Use a new compiled model output path')
    path=allowed(recording_file)
    if path.stat().st_size>4*1024**2:raise ValueError('F32 receipt exceeds4MiB')
    stamp=source_stat(path);blob=path.read_bytes();receipt=json.loads(blob)
    if (type(receipt.get('schema')) is not int or receipt['schema']!=1 or
        receipt.get('method') not in METHODS or not isinstance(receipt.get('factors'),list) or
        not receipt['factors'] or not isinstance(receipt['factors'][0],dict)):
        raise ValueError('Expected an existing compiled free-direction or restricted-scale receipt')
    report,guard,context=_explain_ffn_identifiability(path,allowed,
        target_token_id=receipt['factors'][0].get('target'),top_k=1,
        reuse_verified_receipt=reuse_verified_receipt)
    if (not report.get('compiled_certificate_verified') or
        report['receipt_sha256']!=hashlib.sha256(blob).hexdigest() or source_stat(path)!=stamp):
        raise ValueError('Compiled receipt changed during export verification')
    aliases=[(str(recording_file),str(path),False)]
    def final_verify():
        _verify_resolutions(aliases,{},allowed)
        guard()
        _verify_resolutions(aliases,{},allowed)
        # Also catch changes to an early dependency during the final hash pass.
        for file,identity in report['file_bindings'].items():
            if source_stat(allowed(file))!=identity['stat']:
                raise ValueError('Compiled export dependency changed before publication')
    patch={'schema':1,'method':'dense_last_ffn_f32_v1','source_sha256':report['source_sha256'],
        'tensor':context['certificate']['down'],'columns':context['columns'],
        'factors':context['factors'],'training_applied':False}
    if len(context['columns'])>128:patch['max_columns']=512
    final_verify()
    result=export_mixed_ffn_values(allowed(report['source']),patch,output,
        expected_sha256=report['candidate_sha256_from_verified_receipt'],pre_publish=final_verify)
    return {**result,'recording_file':str(path),'receipt_sha256':report['receipt_sha256'],
        'receipt_method':receipt['method'],'columns':context['columns'],
        'compiled_certificate_verified':True,'compiled_verification':report['compiled_verification'],
        'verification_cache':report['verification_cache'],
        'receipt_recomputed_exactly':False,'new_weight_fit':False,
        'candidate_sha256_verified_before_publication':True,
        'source_and_snapshot_bindings_verified_before_publication':True,
        'file_bindings':report['file_bindings'],
        'native_effect_verified':False,'full_answer_correctness_verified':False}
