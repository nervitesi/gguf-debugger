"""Verify the compact lab patches against V134 and the public native receipts."""
import argparse
import hashlib
from pathlib import Path
import struct

from gguf_debugger.f16_readout_rows import preview_f16_readout_rows
from gguf_debugger.f16_readout_rows_cow import export_cow_f16_readout_rows

from .verify import HERE, REPO, check, digest, equal, read


def recipe(receipt, patch, receipt_sha, ids):
    check(receipt['passed'] is True and patch['arm'] == receipt['arm']
          and patch['admission_sha256'] == receipt_sha, 'Native admission mismatch')
    check(patch['tensor'] == 'output.weight' and patch['width'] == 896, 'Readout layout')
    check(patch['source_file_sha256'] == receipt['original_source_sha256']
          and patch['output_file_sha256'] == receipt['model_sha256'], 'Model identifiers')
    equal(receipt['edited_ids'], ids, 'Expected row IDs')
    equal([r['row_id'] for r in patch['rows']], ids, 'Patch coverage')
    rows = []
    for row in patch['rows']:
        raw = bytes.fromhex(row['row_f16le_hex'])
        check(len(raw) == 1792 and hashlib.sha256(raw).hexdigest() == row['new_row_sha256'], 'Row bytes')
        rows.append(dict(row_id=row['row_id'], source_row_sha256=row['source_row_sha256'],
                         values=list(struct.unpack('<896e', raw))))
    return rows


def check_model(name, base, patch_path, output=None):
    f = HERE / 'native' / (name + '.json')
    receipt = read(f)
    active = read(HERE / 'solutions.json')['arms'][name]['active_ids']
    rows = recipe(receipt, read(patch_path), digest(f), active)
    source = read(HERE / 'freeze.json')['base_model_sha256']
    check(receipt['arm'] == name and source == receipt['original_source_sha256'], 'Unexpected base')
    preview = preview_f16_readout_rows(base, source_sha256=source, rows=rows)
    for k in ('changed_bytes', 'changed_cells'):
        equal(preview[k], receipt[k], 'Change count')
    check(preview['sha256'] == receipt['model_sha256'], 'Candidate SHA-256 mismatch')
    if output is not None:
        export_cow_f16_readout_rows(base, output, source_sha256=source, rows=rows,
                                    expected_sha256=receipt['model_sha256'])
        check(digest(output) == receipt['model_sha256'], 'Exported SHA-256 mismatch')
    return preview['sha256']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=sorted(p.stem for p in (HERE / 'native').glob('*.json')))
    parser.add_argument('base', type=Path, help='Unmodified V134 GGUF')
    parser.add_argument('--patch', type=Path, help='Compact recipe from the lab')
    parser.add_argument('--output', type=Path, help='Optional new GGUF path on a clone-capable Darwin volume')
    args = parser.parse_args()
    default = REPO / 'experiments' / ('e1-minimal-pairs-v2-native-' + args.arm + '-patch.json')
    print(args.arm, check_model(args.arm, args.base, args.patch or default, args.output))
