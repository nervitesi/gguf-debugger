import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import qwen_cache_study as study
from experiments import audit_qwen_cache_loop as audit


class CacheLoopTests(unittest.TestCase):
    def test_native_cache_storage_and_stash_cost(self):
        source = r'''
#include "qwen_cache_loop.h"
#include <cassert>
int main() {
    cache_loop_config c{{16,18,2,0.5f,false,"block",0,0.75f},"separate"};
    assert(cache_loop_storage(24,c).size()==27);
    assert(cache_loop_evaluations(24,c)==27);
    for (auto policy : {"canonical_first", "canonical_last"}) {
        c.policy=policy;
        assert(cache_loop_storage(24,c).size()==24);
        assert(cache_loop_evaluations(24,c)==30);
    }
    c.loop.iterations=1; c.loop.mixing=1;
    assert(cache_loop_evaluations(24,c)==24);
    for (int i=0;i<3;++i) {
        auto bad=c;
        if(i==0) bad.policy="shared_but_unspecified";
        if(i==1) bad.loop.mode="layer";
        if(i==2) { bad.loop.iterations=2; bad.loop.momentum=0.3f; }
        bool rejected=false;
        try { cache_loop_storage(24,bad); } catch(const std::invalid_argument &) {rejected=true;}
        assert(rejected);
    }
}
'''
        with tempfile.TemporaryDirectory() as name:
            d=Path(name);(d/'test.cpp').write_text(source)
            command=['/usr/bin/c++','-std=c++17']
            command += ['-I'+str(study.ROOT/f) for f in ('native','vendor/llama.cpp/include','vendor/llama.cpp/ggml/include')]
            subprocess.run(command+[str(d/'test.cpp'),'-o',str(d/'test')],check=True,capture_output=True)
            subprocess.run([str(d/'test')],check=True)

    def test_reference_functions_match_independent_rational_oracles(self):
        tasks=study.tasks()
        self.assertEqual(len(tasks),16)
        self.assertEqual(sum(len(t['examples'])+len(t['stress_examples']) for t in tasks),192)
        for task in tasks:
            self.assertEqual(study.score(task,task['reference']),['pass']*12)

    def test_new_prompts_are_disjoint_and_opposite_ties_differ(self):
        tasks=study.tasks();prior=study.read(study.PRIOR)
        old={t['prompt'] for k in ('development_tasks','confirmation_tasks') for t in prior[k]}
        self.assertFalse(old & {t['prompt'] for t in tasks})
        self.assertNotEqual(tasks[3]['examples'][2]['expected'],tasks[4]['examples'][2]['expected'])
        self.assertEqual(study.oracle('trunc',[-43,8]),-5)
        self.assertEqual(study.oracle('floor',[-43,8]),-6)
        self.assertEqual(study.oracle('ceil',[40,-8]),-5)

    def test_python_plan_has_one_canonical_slot_and_extra_stash_per_layer(self):
        cfg=study.config()
        a=audit.calls(cfg,'separate');b=audit.calls(cfg,'canonical_last')
        self.assertEqual(len(a),27);self.assertEqual(len(b),30)
        self.assertEqual([x[1] for x in a if x[0]==16],[16,19])
        self.assertEqual([x[1] for x in b if x[0]==16],[16,16,16])
        self.assertEqual([x[2] for x in b if x[0]==16],['body','body','stash'])

    def fixture(self, policy):
        cfg=study.config();cfg['last']=cfg['first']
        plan=audit.calls(cfg,policy);slots=audit.storage(cfg,policy)
        selected={i:p for i,(p,_) in enumerate(slots) if p==16}
        events=[];arrays={};raw=[];offset=0;previous={}
        for f in range(2):
            events.append({'event':'decode','forward':f,'position':f,'tokens':[20+f]})
            for i,(p,_,_,_) in enumerate(plan):
                if p==16:
                    for kind in ('k','v'):
                        arrays[f,f'cache_{kind}cur-{i}']=np.full((1,128),i+f/2+(kind=='v')/4,dtype='<f4')
            for slot in selected:
                last=max(i for i,(_,s,_,_) in enumerate(plan) if s==slot)
                new=np.stack([arrays[f,f'cache_{kind}cur-{last}'] for kind in ('k','v')]).astype('<f2')
                current=np.concatenate((previous[slot],new),axis=1) if f else new
                previous[slot]=current;raw.append(current.tobytes())
                events.append({'event':'kv_snapshot','forward':f,'slot':slot,'physical':16,'iteration':slots[slot][1],
                               'positions':f+1,'half_values':current.size,'offset_bytes':offset,
                               'cache_layers':len(slots),'allocated_kv_bytes':len(slots)*512*128*4,
                               'k_address':1000+slot*2,'v_address':1001+slot*2})
                offset+=current.nbytes
        return cfg,events,arrays,b''.join(raw)

    def test_persisted_KV_matches_stash_or_separate_iteration(self):
        for policy in ('separate','canonical_first','canonical_last'):
            cfg,events,arrays,data=self.fixture(policy)
            with tempfile.TemporaryDirectory() as name:
                p=Path(name)/'kv';p.write_bytes(data)
                checked=audit.audit_kv(events,p,cfg,policy,arrays)
                self.assertGreater(checked['projection_checks'],0)
                self.assertGreater(checked['past_prefix_checks'],0)

    def test_KV_audit_rejects_modified_past(self):
        cfg,events,arrays,data=self.fixture('canonical_last')
        changed=np.frombuffer(data,dtype='<f2').copy();changed[256]=99
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'kv';p.write_bytes(changed.tobytes())
            with self.assertRaisesRegex(AssertionError,'past KV changed'):
                audit.audit_kv(events,p,cfg,'canonical_last',arrays)

    def test_KV_audit_rejects_retaining_body_instead_of_stash(self):
        cfg,events,arrays,data=self.fixture('canonical_first')
        call=max(i for i,x in enumerate(audit.calls(cfg,'canonical_first')) if x[2]=='stash')
        arrays[0,f'cache_kcur-{call}']=arrays[0,f'cache_kcur-{call-1}']
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'kv';p.write_bytes(data)
            with self.assertRaisesRegex(AssertionError,'chosen projection'):
                audit.audit_kv(events,p,cfg,'canonical_first',arrays)

    def test_KV_audit_rejects_aliasing_separate_slots(self):
        cfg,events,arrays,data=self.fixture('separate')
        snapshots=[e for e in events if e['event']=='kv_snapshot']
        snapshots[1]['k_address']=snapshots[0]['k_address']
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'kv';p.write_bytes(data)
            with self.assertRaises(AssertionError):audit.audit_kv(events,p,cfg,'separate',arrays)

    def test_stage_retry_is_refused_before_any_native_call(self):
        with tempfile.TemporaryDirectory() as name:
            d=Path(name);(d/'protocol.json').write_text(json.dumps({'reserve_bytes':0}));(d/'attempt.json').write_text('{}')
            with patch.object(study,'verify'),patch.object(study.subprocess,'run') as native:
                with self.assertRaises(FileExistsError):study.run(d)
                native.assert_not_called()

    def test_request_changes_only_cache_policy_and_keeps_model_and_loop(self):
        with tempfile.TemporaryDirectory() as name:
            d=Path(name);requests=[]
            for arm in study.ARMS[1:]:
                job=study.make_job(d,'fixed.gguf',[{'prompt':'new prompt'}],'new',0,arm,'CPU',[13,42])
                requests.append(study.read(job['request']))
            for req in requests:
                self.assertEqual(req['model_file'],'fixed.gguf');self.assertEqual(req['loop'],study.config())
                self.assertEqual(req['replay_token_ids'],[13,42]);self.assertEqual(req['max_new_tokens'],64)
            self.assertEqual(len({r['cache_policy'] for r in requests}),3)


if __name__=='__main__':unittest.main()
