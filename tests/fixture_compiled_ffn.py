"""Small mathematical source/certificate fixtures; no model export or native calls."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np
from gguf_debugger.float_ffn import plan_float_ffn,_layout,_selected
from gguf_debugger.half_ffn import _trajectory
from gguf_debugger.mixed_ffn import preview_mixed_ffn
from gguf_debugger.compiled_ffn_proof import FREE,SCALE,PLAN_METHODS,MODES
from experiments.readout_margin_qp import solve
from experiments.readout_margin_oracle import HeadMarginOracle
from experiments.direction_scale_oracle import ScaleOracle,reduced_metric


def build(fixture,method,label,parent_receipt=None):
    if parent_receipt is None:
        cal=fixture.trace(label+'-cal',[1,0,1]+[0]*61)
        pp=plan_float_ffn(fixture.cases,fixture.root/(label+'-parent.json'),fixture.allowed,columns=[0,1,2],calibration_trace_files=[str(cal)],direction_mode='target_minus_source')
    else:pp={'recording_file':str(parent_receipt)}
    parent=json.loads(Path(pp['recording_file']).read_text());cert,norm=_layout(fixture.source,np)
    points=[];cal_points=[]
    for entries,dest in [(parent['cases'],points),(parent['calibration_cases'],cal_points)]:
        for case in entries:
            found,_,_,_=_trajectory({k:case[k] for k in ('trace_file','role','target_token_ids')},fixture.source,cert,norm,fixture.allowed,np);dest.extend(found)
    head=cert['readout'];dtype='<f2' if head['type']=='F16' else '<f4'
    with fixture.source.open('rb') as stream:stream.seek(head['file_offset']);h=np.frombuffer(stream.read(head['nbytes']),dtype=dtype).reshape(cert['vocab'],cert['width']).astype(float)*norm
    center=h-h.mean(axis=0);c=center.T@center/len(h);ridge=.1*float(np.trace(c))/len(c);c+=ridge*np.eye(len(c))
    cols=parent['columns'];u=np.array([f['solution'] for f in parent['factors']]).T;old=np.array([f['direction'] for f in parent['factors']]).T
    x=np.array([p['x'][cols] for p in points]);calx=np.array([p['x'][cols] for p in cal_points]);calx/=np.linalg.norm(calx,axis=1)[:,None];g=np.eye(len(cols))+1000*calx.T@calx/len(calx);r=u.T@g@u
    edited=[i for i,check in enumerate(parent['checks']) if check['role']=='edit'];responses=x@u
    oracle=HeadMarginOracle(fixture.source,head,norm,responses[edited],np.array([parent['checks'][i]['target'] for i in edited]),np.array([points[i]['logits']/points[i]['scale'] for i in edited]))
    if method==FREE:d,certificate=solve(c,r,old,oracle);alpha=None;k=None
    else:
        k=reduced_metric(old,c,r);alpha,certificate=solve(k,np.ones((1,1)),np.ones((len(parent['factors']),1)),ScaleOracle(oracle,old));alpha=alpha[:,0];d=old*alpha
    factors=[{'target':f['target'],'source_token_id':f['source_token_id'],'boost':f['boost'],'solution':f['solution'],'direction':d[:,i].tolist(),'direction_mode':MODES[method]} for i,f in enumerate(parent['factors'])]
    plan={'method':PLAN_METHODS[method],'source':str(fixture.source),'source_sha256':parent['source_sha256'],'columns':cols,'factors':factors,'ridge':ridge,'right_metric':r.tolist(),'certificate':certificate,'protocol_sha256':'0'*64}
    if method==SCALE:plan.update(alpha=alpha.tolist(),restricted_metric=k.tolist())
    plan_path=fixture.root/(label+'-direction.json');plan_path.write_text(json.dumps(plan))
    original=_selected(fixture.source,cert['down'],cols,np);stored=np.empty_like(original)
    for row in range(cert['width']):
        for j in range(len(cols)):stored[row,j]=struct.unpack('<f',struct.pack('<f',original[row,j]+math.fsum(f['direction'][row]*f['solution'][j] for f in factors)))[0]
    delta=stored-original;ys=np.array([p['y'] for p in points])+x@delta.T;scales=1/np.sqrt(np.mean(ys*ys,axis=1)+cert['epsilon']);pred=(ys*scales[:,None])@h.T;checks=[]
    for i,old_check in enumerate(parent['checks']):
        target=old_check['desired_token'];margin=float(pred[i,target]-np.max(np.delete(pred[i],target)));protected=old_check['role']=='preserve'
        checks.append({k:old_check[k] for k in ('trace','frame','role','target','desired_token','source_argmax','reconstruction')}|{'protected_logits_max_abs':float(np.max(np.abs(pred[i]-points[i]['logits']))) if protected else None,'pre_RMS_target_gap':None if protected else margin/scales[i],'predicted_scaled_target_margin':margin})
    patch={'schema':1,'method':'dense_last_ffn_f32_v1','source_sha256':parent['source_sha256'],'tensor':cert['down'],'columns':cols,'factors':factors,'training_applied':False}
    preview=preview_mixed_ffn(fixture.source,patch)
    a=deepcopy(parent);a.update(method=method,inputs={**parent['inputs'],'direction_mode':MODES[method]},factors=factors,checks=checks,
        direction_plan_file=str(plan_path),direction_plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),original_response_receipt=pp['recording_file'],
        candidate_sha256=preview['sha256'],candidate_bytes=preview['bytes'],delta_l2=float(np.linalg.norm(delta)),changed_numeric_coefficients=preview['changed_numeric_coefficients'],
        optimizer_used=True,selected_stored_F32_sha256=hashlib.sha256(stored.astype('<f4').tobytes()).hexdigest(),scope='Synthetic source-only certificate fixture, not a capability experiment.')
    if method==SCALE:a.update(scale_alpha=alpha.tolist(),control_definition='0<=alpha<=1, fixed old direction rays')
    receipt=fixture.root/(label+'-compiled.json');receipt.write_text(json.dumps(a));return receipt
