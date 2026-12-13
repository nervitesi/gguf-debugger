"""Protocol checks distinguish requested context, runtime allocation and free sampling."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.weight_only_research import validate_response,validate_run


class WeightOnlyProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.trace=Path(self.temp.name)/"free.jsonl"
        self.config={"ctx_size":128,"n_predict":8,"threads":4,"paired_order_seed":20261128}
        self.expected={"model":"/frozen/model.gguf","adapters":[]}
        self.case={"id":"target","verifier":"number","expected":"48"}
        self.row={"candidate":"merged-gain-2","case_id":"target","returncode":0,"result":"correct",
                  "trace":str(self.trace),"text":"48","stop_reason":"eog"}
        self.events=[{"event":"run","tracing_enabled":False,"interactive":False,"replay_token_ids":[],
            "sampling":"greedy_argmax","logits_file":None,"gpu_layers_requested":0,"n_predict":8,
            "ctx_size":256,"threads":4,"adapter_files":[],"gate_key_execution":False,
            "source_files":[{"path":self.expected["model"]}]},
            {"event":"token","token_id":19,"piece_bytes":[52],"is_eog":False},
            {"event":"token","token_id":23,"piece_bytes":[56],"is_eog":False},
            {"event":"token","token_id":151645,"piece_bytes":[],"is_eog":True},
            {"event":"summary","status":"completed","stop_reason":"eog"}]

    def check_response(self,events):
        self.trace.write_text("".join(json.dumps(e)+"\n" for e in events))
        return validate_response(self.row,self.case,self.expected,self.config,0,"positive-keys-v13")

    def test_padded_native_context_and_header_greedy_are_valid(self):
        response=self.check_response(self.events)
        self.assertTrue(response["answer_correct_eog"])
        self.assertEqual((response["requested_ctx_size"],response["allocated_ctx_size"]),(128,256))
        truncated=copy.deepcopy(self.events);truncated[-1]["stop_reason"]="token_limit"
        self.row["stop_reason"]="token_limit"
        self.assertFalse(self.check_response(truncated)["answer_correct_eog"])

    def test_replay_forced_sampling_tracing_and_different_context_are_rejected(self):
        for key,value in (("sampling","fixed_tokens"),("replay_token_ids",[19,23]),
                          ("tracing_enabled",True),("ctx_size",512),("logits_file","saved.bin")):
            with self.subTest(key=key):
                events=copy.deepcopy(self.events);events[0][key]=value
                with self.assertRaisesRegex(ValueError,"frozen untraced greedy"):self.check_response(events)
        events=copy.deepcopy(self.events);events[1]["selection"]="forced"
        with self.assertRaises(ValueError):self.check_response(events)

    def test_cohort_ledger_must_keep_requested_config_and_unique_pairs(self):
        state={"state":"completed","mode":"evaluate","candidates":{"merged-gain-2":{}},
            "config":{**self.config,"gpu_layers":0,"generation_mode":"free_generation","repeats":1,"include_holdout":False},
            "records":[self.row],"completed":1,"total":1}
        validate_run(state,["merged-gain-2"],[self.case],self.config,0,False)
        changed=copy.deepcopy(state);changed["config"]["ctx_size"]=256
        with self.assertRaises(ValueError):validate_run(changed,["merged-gain-2"],[self.case],self.config,0,False)
        duplicate=copy.deepcopy(state);duplicate["records"]*=2;duplicate["completed"]=duplicate["total"]=2
        with self.assertRaises(ValueError):validate_run(duplicate,["merged-gain-2"],[self.case],self.config,0,False)
