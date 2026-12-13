"""Read-only source/KKT/F32 verification of compiled direction receipts.

Never trust a producer's passed audit, historical protocol, covariance archive
or candidate file. Recompute the existing legacy parent, source moments and
all inequalities; prove the supplied directions via primal/dual KKT, then hash
its actual F32 serialization. No new direction solve, export or native call.
"""
import hashlib
import json
import math
from pathlib import Path
import struct
from . import float_ffn
from .half_ffn import _trajectory
from .ffn_contrast import _bindings,_verify
from .mixed_ffn import preview_mixed_ffn

FREE='joint_margin_float_ffn_response_research_v97'
SCALE='restricted_scale_float_ffn_response_research_v98'
METHODS=(FREE,SCALE)
PLAN_METHODS={FREE:'fixed_v91_response_joint_minimum_centered_readout_margin_v97',SCALE:'restricted_v91_direction_scale_control_v98'}
MODES={FREE:'joint_minimum_centered_readout_margin',SCALE:'restricted_v91_direction_scale'}


def cache_token():
    return (verify_compiled_receipt,_head_proof,_source_points,_json_dependency,_array,_near,_number,
            float_ffn._derive,float_ffn._selected,float_ffn._batches,preview_mixed_ffn,_trajectory)


def _number(value,limit=1e12):
    if type(value) not in (int,float) or not math.isfinite(value) or abs(value)>limit:raise ValueError('Invalid finite compiled certificate scalar')
    return float(value)


def _array(value,shape,np):
    data=np.asarray(value,dtype=object)
    if data.shape!=shape or any(type(v) not in (int,float) for v in data.flat):raise ValueError('Invalid compiled certificate array geometry/types')
    result=np.asarray(value,dtype=float)
    if not np.isfinite(result).all() or np.max(np.abs(result),initial=0)>1e12:raise ValueError('Nonfinite/unbounded compiled certificate array')
    return result


def _near(left,right,np,atol=1e-9):
    if not np.allclose(left,right,rtol=1e-8,atol=atol):raise ValueError('Compiled numerical summary differs from source proof')


def _json_dependency(alias,allowed):
    if not isinstance(alias,(str,Path)) or not str(alias):raise ValueError('Provide a compiled dependency path')
    path=allowed(alias)
    if path.stat().st_size>4*1024**2:raise ValueError('Compiled dependency exceeds4MiB')
    binding=_bindings([path]);data=json.loads(path.read_bytes())
    _verify(binding,allowed)
    return path,data,binding


def _source_points(parent,source,cert,norm,allowed,np):
    points=[];cal=[];tokenizer=None
    for entries,dest in [(parent['cases'],points),(parent['calibration_cases'],cal)]:
        for case in entries:
            found,_,_,tok=_trajectory({k:case[k] for k in ('trace_file','role','target_token_ids')},source,cert,norm,allowed,np)
            if tokenizer is not None and tokenizer!=tok:raise ValueError('Compiled source tokenizers differ')
            tokenizer=tok;dest.extend(found)
    if len(points)!=len(parent['checks']):raise ValueError('Compiled source point count differs')
    for point,check in zip(points,parent['checks']):
        if (point['trace'],point['frame'])!=(check['trace'],check['frame']):raise ValueError('Compiled source point order differs')
    return points,cal,tokenizer


def _head_proof(source,cert,norm,parent,factors,points,cal,plan,np):
    width=cert['width'];vocab=cert['vocab'];count=len(factors)
    if not 1<=width<=1024 or not 2<=vocab<=262144 or not 1<=count<=16:raise ValueError('Compiled proof needs width<=1024,vocabulary<=262144,1..16factors')
    head=cert['readout'];size=2 if head['type']=='F16' else 4;dtype='<f2' if size==2 else '<f4'
    if head['type'] not in ('F16','F32') or head['nbytes']!=width*vocab*size or head['nbytes']>512*1024**2:raise ValueError('Compiled head must be bounded F16/F32')
    cols=parent['columns'];u=np.array([f['solution'] for f in parent['factors']]).T
    x=np.array([p['x'][cols] for p in points]);responses=x@u
    expected=np.array([[f['boost'] if check['target']==f['target'] else 0. for f in parent['factors']] for check in parent['checks']])
    if np.max(np.abs(responses-expected))>1e-6:raise ValueError('Compiled retained U equalities fail')
    g=np.eye(len(cols))
    if cal:
        c=np.array([p['x'][cols] for p in cal]);lengths=np.linalg.norm(c,axis=1)
        if np.any(lengths<1e-12):raise ValueError('Zero compiled calibration vector')
        c=c/lengths[:,None];g+=parent['inputs']['calibration_strength']*(c.T@c)/len(c)
    r=u.T@g@u
    if np.linalg.eigvalsh(r).min()<=0:raise ValueError('Compiled response metric is not positive definite')
    _near(r,_array(plan['right_metric'],(count,count),np),np,1e-12)
    d=_array([f['direction'] for f in factors],(count,width),np).T
    old=_array([f['direction'] for f in parent['factors']],(count,width),np).T
    if np.max(np.linalg.norm(d,axis=0))>100:raise ValueError('Compiled direction norm exceeds100')
    edited=[i for i,check in enumerate(parent['checks']) if check['role']=='edit']
    if not 1<=len(edited)<=48:raise ValueError('Compiled proof needs1..48edit states')
    er=responses[edited];targets=np.array([parent['checks'][i]['target'] for i in edited]);base=np.array([points[i]['logits']/points[i]['scale'] for i in edited])
    def row(token):
        with source.open('rb') as stream:stream.seek(head['file_offset']+token*width*size);raw=stream.read(width*size)
        if len(raw)!=width*size:raise ValueError('Truncated compiled head')
        values=np.frombuffer(raw,dtype=dtype).astype(float)
        if not np.isfinite(values).all() or np.max(np.abs(values))>1e6:raise ValueError('Nonfinite/unbounded compiled head')
        return values*norm
    target_h=np.array([row(int(t)) for t in targets]);target_gain=np.sum((target_h@d)*er,axis=1);witness_gain=np.sum((target_h@old)*er,axis=1)
    scatter=np.zeros((width,width));mean=np.zeros(width);rows=0;worst=witness_worst=-math.inf
    with source.open('rb') as stream:
        for start in range(0,vocab,512):
            n=min(512,vocab-start);stream.seek(head['file_offset']+start*width*size);raw=stream.read(n*width*size)
            if len(raw)!=n*width*size:raise ValueError('Truncated compiled head')
            b=np.frombuffer(raw,dtype=dtype).reshape(n,width).astype(float)
            if not np.isfinite(b).all() or np.max(np.abs(b))>1e6:raise ValueError('Nonfinite/unbounded compiled head')
            b*=norm;local=np.mean(b,axis=0);center=b-local;diff=local-mean;total=rows+n
            scatter+=center.T@center+np.outer(diff,diff)*(rows*n/total);mean+=diff*(n/total);rows=total
            bounds=base[:,start:start+n]-base[np.arange(len(targets)),targets,None]+1.01
            violation=bounds-target_gain[:,None]+er@(b@d).T;wv=bounds-witness_gain[:,None]+er@(b@old).T
            for i,t in enumerate(targets):
                if start<=t<start+n:violation[i,int(t)-start]=wv[i,int(t)-start]=-np.inf
            worst=max(worst,float(np.max(violation)));witness_worst=max(witness_worst,float(np.max(wv)))
    if worst>1e-7 or witness_worst>1e-7:raise ValueError('Compiled whole-vocabulary margin/witness constraint fails')
    centered=scatter/vocab;ridge=.1*float(np.trace(centered))/width
    if not math.isfinite(ridge) or ridge<=0:raise ValueError('Compiled source covariance needs positive trace')
    _near(ridge,_number(plan['ridge']),np,1e-12);c=centered+ridge*np.eye(width)
    mode=plan['method'];is_scale=mode==PLAN_METHODS[SCALE]
    if is_scale:
        alpha=_array(plan['alpha'],(count,),np)
        if np.max(-alpha)>1e-7 or np.max(alpha-1)>1e-7 or not np.array_equal(d,old*alpha):raise ValueError('Compiled alpha box or exact old-direction scaling fails')
        k=(old.T@c@old)*r;_near(k,_array(plan['restricted_metric'],(count,count),np),np,1e-12)
        variable=alpha;gradient=k@alpha;dual=np.zeros(count);objective=float(alpha@gradient);witness_objective=float(np.ones(count)@k@np.ones(count))
    else:
        variable=d;gradient=c@d@r;dual=np.zeros_like(d);objective=float(np.sum(d*gradient));witness_objective=float(np.sum(old*(c@old@r)))
    certificate=plan['certificate'];active=certificate.get('active_constraints')
    if not isinstance(active,list) or not 1<=len(active)<=128:raise ValueError('Compiled certificate needs1..128active constraints')
    complementarity=dual_bound=0.;seen=set()
    for entry in active:
        if not isinstance(entry,dict) or set(entry)!={'key','left','right','bound','multiplier','slack'}:raise ValueError('Invalid compiled active constraint')
        key=entry['key']
        if not isinstance(key,list):raise ValueError('Invalid compiled constraint key')
        if is_scale and len(key)==3 and key[0]=='box':
            j,side=key[1:]
            if type(j) is not int or not 0<=j<count or side not in ('lower','upper'):raise ValueError('Invalid compiled box key')
            left=np.zeros(count);left[j]=1. if side=='lower' else -1.;right=np.ones(1);bound=0. if side=='lower' else -1.;normal=left
        else:
            pair=key[1:] if is_scale and len(key)==3 and key[0]=='token' else key if not is_scale and len(key)==2 else []
            if len(pair)!=2 or any(type(v) is not int for v in pair):raise ValueError('Invalid compiled token constraint key')
            state,rival=pair
            if not 0<=state<len(edited) or not 0<=rival<vocab or rival==int(targets[state]):raise ValueError('Compiled active rival outside source state')
            contrast=target_h[state]-row(rival);bound=float(base[state,rival]-base[state,targets[state]]+1.01)
            left=(contrast@old)*er[state] if is_scale else contrast;right=np.ones(1) if is_scale else er[state];normal=left if is_scale else np.outer(left,right)
        frozen=tuple(key)
        if frozen in seen:raise ValueError('Duplicated compiled active constraint')
        seen.add(frozen)
        _near(left,_array(entry['left'],left.shape,np),np,1e-10);_near(right,_array(entry['right'],right.shape,np),np,1e-10)
        _near(bound,_number(entry['bound']),np);lam=_number(entry['multiplier'])
        if lam<0:raise ValueError('Negative compiled dual multiplier')
        slack=float(np.sum(normal*variable)-bound);_near(slack,_number(entry['slack']),np)
        complementarity=max(complementarity,abs(lam*slack));dual+=lam*normal;dual_bound+=lam*bound
    stationarity=float(np.linalg.norm(gradient-dual)/max(1.,np.linalg.norm(gradient)))
    # A small gradient alone is weak in low-curvature directions. Recover the
    # unique minimizer from the dual certificate in a spectral metric basis,
    # matching the original independent direction/scale audit's1e-7 gate.
    if is_scale:
        values,basis=np.linalg.eigh(k)
        if values.min()<=0:raise ValueError('Compiled restricted metric is not positive definite')
        recovered=basis@((basis.T@dual)/values)
    else:
        values,basis=np.linalg.eigh(c);rv,rq=np.linalg.eigh(r)
        if values.min()<=0 or rv.min()<=0:raise ValueError('Compiled metrics are not positive definite')
        recovered=basis@((basis.T@dual@rq)/values[:,None]/rv[None,:])@rq.T
    reconstruction=float(np.max(np.abs(recovered-variable)))
    if reconstruction>1e-7:raise ValueError('Compiled optimum reconstruction exceeds1e-7')
    dual_objective=2*dual_bound-float(np.sum(variable*dual));gap=objective-dual_objective
    if (stationarity>1e-8 or complementarity>1e-6 or abs(gap)>2e-6+1e-8*max(1.,abs(objective)) or
        objective>witness_objective+1e-8*max(1.,abs(witness_objective))):raise ValueError('Compiled primal/dual/KKT certificate fails')
    for key,value in [('objective',objective),('feasible_witness_objective',witness_objective),('dual_objective',dual_objective)]:_near(value,_number(certificate[key]),np)
    return {'method':mode,'whole_vocabulary_token_constraints_checked':len(edited)*(vocab-1),'box_constraints_checked':2*count if is_scale else 0,
        'maximum_token_primal_violation':worst,'stationarity_relative_residual':stationarity,'complementarity_max_abs':complementarity,
        'spectral_optimum_reconstruction_max_abs':reconstruction,
        'objective':objective,'feasible_witness_objective':witness_objective,'primal_dual_gap':gap,'ridge':ridge,
        'source_covariance_recomputed':True,'producer_passed_audit_trusted':False,'direction_norms':np.linalg.norm(d,axis=0).tolist()}


def verify_compiled_receipt(a,allowed,source,cert,norm,np,*,parent_proof_lookup=None):
    method=a['method']
    if method not in METHODS:raise ValueError('Unsupported compiled F32 method')
    if cert['width']>1024 or cert['vocab']>262144 or cert['readout']['nbytes']>512*1024**2:
        raise ValueError('Compiled proof source exceeds width/vocabulary/head budget')
    parent_path,parent,parent_bindings=_json_dependency(a.get('original_response_receipt'),allowed)
    plan_path,plan,plan_bindings=_json_dependency(a.get('direction_plan_file'),allowed)
    if (type(parent.get('schema')) is not int or parent['schema']!=1 or parent.get('method')!=float_ffn.METHOD or not isinstance(parent.get('inputs'),dict) or
        parent['inputs'].get('direction_mode')!='target_minus_source' or parent['inputs'].get('columns') is None):
        raise ValueError('Compiled receipts require an explicit-coordinate legacy contrast parent')
    if plan_bindings[str(plan_path)]['sha256']!=a.get('direction_plan_sha256'):raise ValueError('Compiled direction plan SHA differs')
    reused_parent=None
    if parent_proof_lookup is not None:
        reused_parent=parent_proof_lookup(parent_path,parent_bindings[str(parent_path)],source,cert,allowed)
    if reused_parent is None:
        expected_parent=float_ffn._derive(**parent['inputs'],allowed=allowed)
        if expected_parent!=parent:raise ValueError('Compiled legacy parent differs from recomputed source receipt')
    else:
        for f,identity in reused_parent['bindings'].items():
            if f in parent_bindings and parent_bindings[f]!=identity:raise ValueError('Verified parent dependency changed')
            parent_bindings[f]=identity
    if (a.get('source')!=str(source) or a.get('source_sha256')!=parent['source_sha256'] or a.get('certificate')!=parent['certificate'] or
        a.get('inputs')!={**parent['inputs'],'direction_mode':MODES[method]}):raise ValueError('Compiled source/input/certificate differs from parent')
    if (plan.get('method')!=PLAN_METHODS[method] or plan.get('source')!=str(source) or plan.get('source_sha256')!=parent['source_sha256'] or
        plan.get('columns')!=parent['columns'] or plan.get('factors')!=a.get('factors')):raise ValueError('Compiled direction plan/source/factors differ')
    factors=a['factors']
    if not isinstance(factors,list) or len(factors)!=len(parent['factors']):raise ValueError('Compiled factor count differs')
    factor_mode='restricted_v91_direction_scale' if method==SCALE else 'joint_minimum_centered_readout_margin'
    for factor,old in zip(factors,parent['factors']):
        if set(factor)!={'target','source_token_id','boost','solution','direction','direction_mode'} or factor['direction_mode']!=factor_mode:
            raise ValueError('Invalid compiled factor schema/mode')
        if type(factor['target']) is not int or type(factor['source_token_id']) is not int:raise ValueError('Compiled factor token IDs must be integers')
        _number(factor['boost'],1e6)
        for key in ('target','source_token_id','boost','solution'):
            if factor[key]!=old[key]:raise ValueError('Compiled retained response definition differs')
    extras={'direction_plan_file','direction_plan_sha256','original_response_receipt'}|({'scale_alpha','control_definition'} if method==SCALE else set())
    if set(a)!=set(parent)|extras:raise ValueError('Unexpected compiled receipt fields')
    changed={'method','inputs','factors','checks','delta_l2','selected_stored_F32_sha256','candidate_sha256','candidate_bytes','changed_numeric_coefficients','optimizer_used','scope'}
    for key in set(parent)-changed:
        if a[key]!=parent[key]:raise ValueError('Compiled inherited receipt field differs: '+key)
    if a['optimizer_used'] is not True or not isinstance(a['scope'],str) or len(a['scope'])>10000:raise ValueError('Invalid compiled provenance/scope')
    if method==SCALE:
        if a['scale_alpha']!=plan['alpha'] or not isinstance(a['control_definition'],str) or len(a['control_definition'])>10000:raise ValueError('Compiled scale metadata differs')
    points,cal,tokenizer=_source_points(parent,source,cert,norm,allowed,np)
    summary=_head_proof(source,cert,norm,parent,factors,points,cal,plan,np)
    # Compile exactly as the generic F32 writer, without creating a file.
    cols=parent['columns'];original=float_ffn._selected(source,cert['down'],cols,np);stored=np.empty_like(original)
    for row in range(cert['width']):
        for j in range(len(cols)):
            value=float(original[row,j])+math.fsum(f['direction'][row]*f['solution'][j] for f in factors)
            stored[row,j]=struct.unpack('<f',struct.pack('<f',value))[0]
    if not np.isfinite(stored).all():raise ValueError('Nonfinite compiled stored F32')
    delta=stored-original;delta_l2=float(np.linalg.norm(delta))
    if delta_l2>parent['inputs']['max_delta_l2']:raise ValueError('Compiled stored F32 delta exceeds bound')
    _near(delta_l2,_number(a['delta_l2']),np)
    if hashlib.sha256(stored.astype('<f4').tobytes()).hexdigest()!=a['selected_stored_F32_sha256']:raise ValueError('Compiled stored F32 scalar hash differs')
    if type(a['changed_numeric_coefficients']) is not int or a['changed_numeric_coefficients']!=int(np.count_nonzero(delta)):raise ValueError('Compiled changed-cell count differs')
    all_points=points+cal;y=np.array([p['y'] for p in all_points])+np.array([p['x'][cols] for p in all_points])@delta.T
    scale=1/np.sqrt(np.mean(y*y,axis=1)+cert['epsilon']);h=y*norm*scale[:,None];checks=a['checks']
    if not isinstance(checks,list) or len(checks)!=len(points):raise ValueError('Compiled hard check count differs')
    protected=0.;minimum_gap=math.inf
    for start,rows,_ in float_ffn._batches(source,cert['readout'],list(h)):
        for i,predicted in enumerate(rows,start):
            if i>=len(points):continue
            point=points[i];old=parent['checks'][i];check=checks[i];predicted=np.asarray(predicted);target=old['desired_token']
            fixed={k:old[k] for k in ('trace','frame','role','target','desired_token','source_argmax','reconstruction')}
            if set(check)!=set(fixed)|{'protected_logits_max_abs','pre_RMS_target_gap','predicted_scaled_target_margin'} or any(check[k]!=v for k,v in fixed.items()):raise ValueError('Compiled check role/order/target differs')
            margin=float(predicted[target]-np.max(np.delete(predicted,target)));gap=margin/float(scale[i])
            if old['role']=='preserve':
                drift=float(np.max(np.abs(predicted-point['logits'])));protected=max(protected,drift)
                if drift>.001 or int(np.argmax(predicted))!=target or check['pre_RMS_target_gap'] is not None:raise ValueError('Compiled stored F32 protected logits fail')
                _near(drift,_number(check['protected_logits_max_abs']),np)
            else:
                minimum_gap=min(minimum_gap,gap)
                if gap<parent['inputs']['score_gap'] or check['protected_logits_max_abs'] is not None:raise ValueError('Compiled stored F32 target gap fails')
                _near(gap,_number(check['pre_RMS_target_gap']),np)
            _near(margin,_number(check['predicted_scaled_target_margin']),np)
    patch={'schema':1,'method':'dense_last_ffn_f32_v1','source_sha256':parent['source_sha256'],'tensor':cert['down'],'columns':cols,'factors':factors,'training_applied':False}
    if parent['inputs'].get('max_columns',128)!=128:patch['max_columns']=parent['inputs']['max_columns']
    preview=preview_mixed_ffn(source,patch)
    if preview['sha256']!=a['candidate_sha256'] or type(a['candidate_bytes']) is not int or preview['bytes']!=a['candidate_bytes']:raise ValueError('Compiled source-only candidate SHA/size differs')
    bindings={**parent_bindings,**plan_bindings};_verify(bindings,allowed)
    summary.update(parent_exact_recomputation_verified=True,
        parent_exact_proof_reused_on_compiled_cache_miss=reused_parent is not None,
        stored_F32_candidate_hash_verified=True,stored_F32_delta_L2=delta_l2,
        stored_F32_protected_logits_max_abs=protected,stored_F32_minimum_edit_pre_RMS_gap=minimum_gap,
        calibration_vectors_checked=len(cal),hard_vectors_checked=len(points),candidate_file_read=False,
        response_functions_fixed_in_compiled_certificate=True)
    resolutions=[(str(a['original_response_receipt']),str(parent_path),False),(str(a['direction_plan_file']),str(plan_path),False)]
    if reused_parent is not None:resolutions+=reused_parent['resolutions']
    return {'bindings':bindings,'resolutions':resolutions,
        'parent_path':str(parent_path),'parent_identity':parent_bindings[str(parent_path)],'parent_recomputed':reused_parent is None,
        'vectors':[p['x'][cols].tolist() for p in points],'calibration':[p['x'][cols].tolist() for p in cal],'tokenizer':tokenizer,'verification':summary}
