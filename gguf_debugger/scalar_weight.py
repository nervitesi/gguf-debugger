"""Identify one dense F32 coefficient from weighted recorded native operands.

The caller supplies an aggregation of matrix outputs and a desired activation.
This is a local scalar inverse, not automatic semantic localization. Candidate
columns are tested algebraically across edit/preservation constraints, without
an optimizer, gradients, training, a donor model or model execution.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct

from .provenance import source_stat
from .weight_recording import compare_recording
from .rewrite import _output_model


def _record(file, output_channel, allowed):
    path = allowed(file)
    if path.stat().st_size > 256*1024:
        raise ValueError('Weight recording exceeds 256 KiB')
    stamp = source_stat(path)
    packet = json.loads(path.read_text())
    source = allowed(packet['file_mapping']['source'])
    # The established auditor verifies previews, full operands, GGUF row bytes,
    # offsets, unchanged source identity, finite products and recording budgets.
    checked = compare_recording(path, source, allowed)
    view = packet['weight_view']
    if view['weight_type'].lower() != 'f32' or view['weight_shape'][2:] != [1,1]:
        raise ValueError('Scalar plans require a dense, directly mapped F32 matrix')
    rows = [r for r in view['rows'] if r['output_channel'] == output_channel]
    mapped = [r for r in packet['file_mapping']['rows'] if r['output_channel'] == output_channel]
    if len(rows) != 1 or len(mapped) != 1:
        raise ValueError('Requested output channel is missing or ambiguous')
    width = view['weight_shape'][0]
    storage = view['input_storage']
    sidecar = allowed(path.parent/storage['data_file'])
    side_stamp = source_stat(sidecar)
    with sidecar.open('rb') as file:
        file.seek(storage['offset_bytes'])
        raw = file.read(width*4)
    if len(raw) != width*4:
        raise ValueError('Incomplete recorded scalar-repair input')
    inputs = list(struct.unpack('<'+str(width)+'f', raw))
    row = rows[0]
    offset = mapped[0]['row_file_offset']
    with source.open('rb') as file:
        file.seek(offset)
        row_raw = file.read(width*4)
    if len(row_raw) != width*4:
        raise ValueError('Incomplete source row')
    weights = list(struct.unpack('<'+str(width)+'f', row_raw))
    if source_stat(path) != stamp or source_stat(sidecar) != side_stamp:
        raise ValueError('Recording changed while reading scalar constraints')
    return {'recording':path, 'recording_sha256':checked['recording_sha256'],
            'source':source,'source_stat':packet['file_mapping']['source_stat'],
            'tensor':view['weight_name'],'row_offset':offset,'width':width,
            'weights':weights,'inputs':inputs,'observed_output':row['observed_output'],
            'reference_residual':row['decoded_f32_dot']-row['observed_output'],
            'visible_columns':set(range(view['column_start'],view['column_start']+view['column_count'])),
            'graph_epoch':view['graph_epoch'],'token_row':view.get('token_row'),
            'sidecar_sha256':hashlib.sha256(raw).hexdigest(),
            'stats':{str(path):stamp,str(sidecar):side_stamp,str(source):packet['file_mapping']['source_stat']}}


def plan_scalar_weight(constraints, output_channel, candidate_columns, output, allowed,
                       tolerance=1e-5, max_abs_delta=10., _full=False):
    if (type(output_channel) is not int or output_channel < 0 or
            not isinstance(constraints,list) or not 1 <= len(constraints) <= 16 or
            not math.isfinite(tolerance) or not 0 < tolerance <= .01 or
            not math.isfinite(max_abs_delta) or not 0 < max_abs_delta <= 100):
        raise ValueError('Invalid scalar constraint count/channel/tolerance/delta bound')
    term_count = sum(len(c.get('terms',[])) for c in constraints)
    if not 1 <= term_count <= 32:
        raise ValueError('Use 1..32 total recorded terms')
    records = {};groups = [];reference = None;visible = None
    for constraint in constraints:
        role = constraint.get('role','edit')
        terms = constraint.get('terms',[])
        if role not in ('edit','preserve') or not terms:
            raise ValueError('Each edit/preservation constraint needs recorded terms')
        group_terms = []
        for term in terms:
            coefficient = term.get('coefficient',1.)
            if type(coefficient) not in (int,float) or not math.isfinite(coefficient) or abs(coefficient)>100:
                raise ValueError('Term coefficient must be finite and bounded by100')
            path = allowed(term['recording_file'])
            if path not in records:
                records[path] = _record(path,output_channel,allowed)
            record = records[path]
            if abs(record['reference_residual']) > tolerance:
                raise ValueError('Recorded F32 matrix output is inconsistent with its full operands')
            if reference is None:
                reference = record;visible = record['visible_columns'].copy()
            if any(record[key] != reference[key] for key in ('source','source_stat','tensor','row_offset','width','weights')):
                raise ValueError('Every term must refer to the exact same unchanged F32 matrix row')
            visible &= record['visible_columns']
            group_terms.append((record,float(coefficient)))
        before = math.fsum(c*r['observed_output'] for r,c in group_terms)
        desired = before if role == 'preserve' else constraint.get('desired_output')
        if type(desired) not in (int,float) or not math.isfinite(desired) or abs(desired)>1e6:
            raise ValueError('Desired output must be a finite scalar bounded by1e6')
        groups.append({'role':role,'terms':group_terms,'before':before,'desired':float(desired)})
    if all(abs(g['desired']-g['before'])<=tolerance for g in groups):
        raise ValueError('All constraints already satisfied; no identifiable correction required')
    columns = sorted(visible) if candidate_columns is None else candidate_columns
    if (not isinstance(columns,list) or not 1 <= len(columns) <= 128 or len(set(columns)) != len(columns) or
            any(type(c) is not int or not 0 <= c < reference['width'] for c in columns)):
        raise ValueError('Use1..128 distinct candidate columns inside the recorded row')
    candidates=[];diagnostics=[]
    for column in columns:
        sensitivity=[math.fsum(c*r['inputs'][column] for r,c in g['terms']) for g in groups]
        informative=[i for i,g in enumerate(groups) if abs(g['desired']-g['before'])>tolerance and abs(sensitivity[i])>1e-12]
        if not informative:
            diagnostics.append({'column':column,'status':'uninformative'});continue
        pivot=max(informative,key=lambda i:abs(sensitivity[i]))
        delta=(groups[pivot]['desired']-groups[pivot]['before'])/sensitivity[pivot]
        old=reference['weights'][column]
        try:
            value=struct.unpack('<f',struct.pack('<f',old+delta))[0]
        except (OverflowError,struct.error):
            diagnostics.append({'column':column,'status':'F32_overflow'});continue
        actual_delta=value-old
        if not math.isfinite(value) or abs(actual_delta)>max_abs_delta:
            diagnostics.append({'column':column,'status':'delta_bound'});continue
        predicted=[g['before']+actual_delta*x for g,x in zip(groups,sensitivity)]
        error=max(abs(y-g['desired']) for y,g in zip(predicted,groups))
        if not math.isfinite(error) or error>tolerance:
            diagnostics.append({'column':column,'status':'incompatible','max_abs_residual':error});continue
        item={'column':column,'before':old,'after_f32':value,'delta_f32':actual_delta,
              'sensitivities':sensitivity,'predicted_outputs':predicted,'max_abs_residual':error}
        candidates.append(item);diagnostics.append({'column':column,'status':'compatible','max_abs_residual':error})
    if len(candidates) != 1:
        raise ValueError('No compatible scalar coefficient' if not candidates else 'Ambiguous scalar coefficients; add independent constraints or restrict candidate columns')
    selected=candidates[0]
    for record in records.values():
        for file,stamp in record['stats'].items():
            if source_stat(Path(file)) != stamp:
                raise ValueError('A scalar-plan source or recording changed')
    artifact={'schema':1,'method':'direct_recorded_scalar_v1','source':str(reference['source']),
              'source_stat':reference['source_stat'],'tensor':reference['tensor'],'output_channel':output_channel,
              'width':reference['width'],'file_offset':reference['row_offset']+4*selected['column'],
              'candidate_columns':columns,'selected':selected,'candidate_diagnostics':diagnostics,
              'tolerance':tolerance,'max_abs_delta':max_abs_delta,
              'constraints':[{'role':g['role'],'desired_output':g['desired'],'observed_before':g['before'],
                              'terms':[{'recording_file':str(r['recording']),'coefficient':c,
                                        'recording_sha256':r['recording_sha256'],'input_operand_sha256':r['sidecar_sha256'],
                                        'graph_epoch':r['graph_epoch'],'token_row':r['token_row']} for r,c in g['terms']]}
                             for g in groups],
              'snapshot_is_current':False,'pause_id':None,'model_processes':0,'training_applied':False,
              'weights_applied':False,'native_effect_verified':False,'full_answer_correctness_verified':False,
              'scope':'One declared dense F32 row and a unique consistent scalar column under supplied linear aggregation. Aggregation/desired activation semantics are caller-supplied; downstream effects need native tests.'}
    if _full:
        return artifact
    with Path(output).open('x') as handle:
        json.dump(artifact,handle,indent=2,allow_nan=False);handle.write('\n')
    return artifact | {'recording_file':str(Path(output).resolve())}


def export_scalar_weight(recording_file,output,allowed):
    path=allowed(recording_file)
    if path.stat().st_size>2*1024**2:
        raise ValueError('Scalar coefficient plan exceeds2MiB')
    artifact=json.loads(path.read_text())
    if artifact.get('method')!='direct_recorded_scalar_v1':
        raise ValueError('Expected a direct scalar coefficient plan')
    expected=plan_scalar_weight(artifact['constraints'],artifact['output_channel'],artifact['candidate_columns'],None,allowed,
                               tolerance=artifact['tolerance'],max_abs_delta=artifact['max_abs_delta'],_full=True)
    if artifact!=expected:
        raise ValueError('Scalar plan differs from recomputed recorded constraints')
    source=allowed(artifact['source']);output=Path(output).absolute()
    if output.resolve()==source:
        raise ValueError('Refuse source overwrite')
    stamp=source_stat(source)
    if stamp!=artifact['source_stat']:
        raise ValueError('Scalar source changed after plan reconstruction')
    offset=artifact['file_offset'];payload=struct.pack('<f',artifact['selected']['after_f32'])
    with _output_model(output) as out:
        with source.open('rb') as original:
            remaining=offset
            while remaining:
                chunk=original.read(min(1024**2,remaining))
                if not chunk:
                    raise ValueError('Truncated source before scalar coefficient')
                out.write(chunk);remaining-=len(chunk)
            if original.read(4)!=struct.pack('<f',artifact['selected']['before']):
                raise ValueError('Source scalar coefficient changed')
            out.write(payload);shutil.copyfileobj(original,out,1024**2)
        out.flush();out.seek(0);changed=0;position=0
        with source.open('rb') as original,os.fdopen(os.dup(out.fileno()),'rb') as check:
            while True:
                a,b=original.read(1024**2),check.read(1024**2)
                if len(a)!=len(b):
                    raise ValueError('Scalar export file size differs')
                if not a:break
                if a!=b:
                    for i,(x,y) in enumerate(zip(a,b)):
                        if x!=y:
                            changed+=1
                            if not offset<=position+i<offset+4:
                                raise ValueError('Collateral change outside the scalar coefficient')
                position+=len(a)
        if source_stat(source)!=stamp:
            raise ValueError('Source changed during scalar export')
    return {'file':str(output.resolve()),'source':str(source),'recording_file':str(path),
            'tensor':artifact['tensor'],'output_channel':artifact['output_channel'],
            'column':artifact['selected']['column'],'before':artifact['selected']['before'],
            'after_f32':artifact['selected']['after_f32'],'file_offset':offset,
            'bytes':output.stat().st_size,'changed_bytes':changed,'all_other_file_bytes_identical':True,
            'native_effect_verified':False,'full_answer_correctness_verified':False,'adapter_required':False}
