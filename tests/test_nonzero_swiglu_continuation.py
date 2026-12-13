import inspect,json,tempfile,unittest,copy
from pathlib import Path
from unittest import mock
from experiments.nonzero_swiglu_continuation import ROOT,metal_offload_logged,helper_namespace,checked_cache,transformed,old_helper


class SwiGLUContinuationTests(unittest.TestCase):
    def test_offload_marker_read_as_bytes_preserves_invalid_log(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.log';raw=b'load_tensors: offloaded 25/25 layers to GPU\n +\x8a\xb6';p.write_bytes(raw)
            self.assertTrue(metal_offload_logged(p));self.assertEqual(p.read_bytes(),raw)
            with self.assertRaises(UnicodeDecodeError):p.read_text()
            p.write_bytes(b'bad \x8a\xb6');self.assertFalse(metal_offload_logged(p))

    def test_native_adapter_checks_offload_without_decoding_token_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            def fake_run(cmd,**kwargs):
                path=Path(cmd[cmd.index('--output')+1]);path.write_text(json.dumps({'event':'summary','status':'completed'})+'\n')
                kwargs['stdout'].buffer.write(b'load_tensors: offloaded 25/25 layers to GPU\n\x8a\xb6')
            original=old_helper.native
            with mock.patch.object(old_helper.subprocess,'run',side_effect=fake_run) as launch:
                path,events=helper_namespace()['native'](Path(d),'one','fake.gguf','prompt','Metal',64)
                self.assertEqual(launch.call_count,1);self.assertEqual(events[-1]['status'],'completed')
                self.assertTrue(path.with_suffix('.log').read_bytes().endswith(b'\x8a\xb6'))
            self.assertIs(old_helper.native,original)

    def test_invalid_complete_saved_reply_classified_not_repaired(self):
        namespace=helper_namespace();events=[{'event':'token','token_id':3,'is_eog':False,'piece_bytes':list(b' a // b +\x8a\xb6')},
            {'event':'token','token_id':151645,'is_eog':True,'piece_bytes':[]},{'event':'summary','status':'completed','stop_reason':'eog'}]
        namespace['native']=lambda *args,**kwargs:(ROOT/'unit-not-written.jsonl',events)
        exec(compile(inspect.getsource(old_helper.free_record),'[test unchanged reconstruction]','exec'),namespace)
        r=namespace['free_record'](ROOT,'unused','fake.gguf','prompt','Metal','def f(a,b):\n    return','f',['a','b'],[{'arguments':[7,3],'expected':3}])
        self.assertEqual(r['evaluation']['status'],'invalid_python');self.assertEqual(r['stop_reason'],'eog');self.assertIn('\ufffd',r['completion'])
        self.assertEqual(r['token_ids'],[3,151645])

    def test_only_exact_terminal_cached_request_is_reusable(self):
        model=(ROOT/'fake.gguf').resolve();events=[{'source_files':[{'path':str(model)}],'n_predict':0,'replay_token_ids':[3],'gpu_layers_requested':0},
             {'event':'summary','status':'completed'}]
        read=lambda _: (events,[],b'')
        self.assertIs(checked_cache(ROOT/'not-written.jsonl',model,'CPU',0,[3],False,read),events)
        for field,value in [('n_predict',64),('replay_token_ids',[4]),('gpu_layers_requested',99)]:
            bad=copy.deepcopy(events);bad[0][field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):checked_cache(ROOT/'unused',model,'CPU',0,[3],False,lambda _:(bad,[],b''))
        bad=copy.deepcopy(events);bad[-1]['status']='failed'
        with self.assertRaises(AssertionError):checked_cache(ROOT/'unused',model,'CPU',0,[3],False,lambda _:(bad,[],b''))
        compile(transformed(),'[validated continuation transformation]','exec')


if __name__=='__main__':unittest.main()
