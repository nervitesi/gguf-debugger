"""Dense multi-block interventions and stopping/coverage semantics in real graphs."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import patch

from fixture_gguf import write_tiny_qwen2
from gguf_debugger.jobs import TraceJobs
from gguf_debugger.laboratory import Laboratory
from gguf_debugger.reader import GGUF
from gguf_debugger.traces import activation_read

NATIVE=os.environ.get("GGUF_DEBUG_NATIVE")


@unittest.skipUnless(NATIVE,"Set GGUF_DEBUG_NATIVE for real causal sequence execution")
class DenseCausalSequenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.model=write_tiny_qwen2(self.root/"dense.gguf")
        with GGUF(self.model) as model:
            tensors={name:model.tensor(name) for name in ("token_embd.weight","output.weight",
                     "blk.0.ffn_gate.weight","blk.0.ffn_up.weight","blk.0.ffn_down.weight")}
        with self.model.open("r+b") as file:
            file.seek(tensors["token_embd.weight"]["file_offset"])
            file.write(struct.pack("<32f",1,1,*([0]*30))*260)
            file.seek(tensors["output.weight"]["file_offset"]+2*32*4)
            file.write(struct.pack("<32f",1,*([0]*31)))
            for name in ("blk.0.ffn_gate.weight","blk.0.ffn_up.weight"):
                file.seek(tensors[name]["file_offset"]);file.write(struct.pack("<f",.1))
            values=[0.]*(64*32);values[0]=.2;values[64]=-.1
            file.seek(tensors["blk.0.ffn_down.weight"]["file_offset"]);file.write(struct.pack("<2048f",*values))
        self.digest=hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.jobs=TraceJobs(str(Path(NATIVE).resolve()),self.root/"work");self.addCleanup(self.jobs.close)
        self.lab=Laboratory(self.root/"labs",self.jobs,[self.root]);self.addCleanup(self.lab.close)
        self.lid=self.lab.create("Synthetic dense full-answer intervention")["lab_id"]
        self.lab.add_case(self.lid,{"id":"known","prompt":"Hi","expected":"A","split":"development","group":"one",
                                  "verifier":"exact","oracle":{"kind":"human","verified_by":"untrained fixture"}})
        self.lab.freeze(self.lid);self.lab.register(self.lid,"base",self.model)

    def wait(self,started):
        for _ in range(1000):
            state=self.lab.status(self.lid,started["run_id"])
            if state["state"]!="running":break
            time.sleep(.01)
        self.assertEqual(state["state"],"completed",state)
        return state

    def test_two_dense_blocks_scale_real_outputs_and_keep_immutable_weights(self):
        for gpu in (0,99):
            state=self.wait(self.lab.causal_decode_start(self.lid,"base","known",[0,1],[0],[0],
                component="ffn_out",gpu_layers=gpu,n_predict=4))
            self.assertTrue(state["controls_validated"],state)
            self.assertTrue(all(r["answer_complete"] for r in state["records"]))
            edited=state["records"][-1]
            self.assertEqual({e["name"] for e in edited["edits"]},{"ffn_out-0","ffn_out-1"})
            self.assertEqual({e["step"] for e in edited["edits"]},{0})
            self.assertGreater(max(r["max_abs_logit_delta"] for r in edited["common_prefix_effect"]["rows"]),0)
            events=[json.loads(line) for line in Path(edited["trace"]).read_text().splitlines()]
            self.assertEqual(sum(e["event"]=="logits" for e in events),1)
            self.assertFalse(any(e.get("phase")=="decode" for e in events))
            for edit in edited["edits"]:
                row=next((i,r) for i,r in enumerate(events) if r.get("event_index")==edit["after_tensor_event_index"])
                self.assertEqual(row[1]["op"],"MUL_MAT")
                self.assertIsNone(edit["expert_slot"])
                values=activation_read(edited["trace"],row[0],count=32)["values"]
                self.assertEqual(set(values),{0.})
            self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)

    def test_eog_does_not_count_as_a_reached_future_prediction(self):
        state=self.wait(self.lab.causal_decode_start(self.lid,"base","known",[0],[1],[0],component="ffn_out",n_predict=4))
        self.assertFalse(state["controls_validated"])
        for row in state["records"]:
            self.assertEqual(row["result"],"not_reached")
            self.assertEqual(row["edits"],[])
            self.assertEqual(row["unreached"],[{"step":1,"node":"ffn_out-0"}])
            self.assertEqual(row["stop_reason"],"eog")

    def test_invalid_schedule_or_insufficient_disk_creates_no_native_trial(self):
        for kwargs in ({"steps":[True]},{"steps":[4]},{"blocks":[0,0]},{"slots":[0]},
                       {"component":"moe_gate"},{"factors":[float("nan")]},{"n_predict":True},{"expert_groups":[[0]]}):
            args={"blocks":[0],"steps":[0],"factors":[0],"component":"ffn_out","n_predict":4,**kwargs}
            with self.assertRaises(ValueError):self.lab.causal_decode_start(self.lid,"base","known",**args)
        with patch("gguf_debugger.causal_sequence.shutil.disk_usage",return_value=type("Space",(),{"free":0})()):
            with self.assertRaisesRegex(ValueError,"Insufficient disk"):
                self.lab.causal_decode_start(self.lid,"base","known",[0],[0],[0],component="ffn_out")
        self.assertEqual(self.jobs.jobs,{})

    def test_cancellation_stops_a_live_trial_and_keeps_the_ledger(self):
        started=self.lab.causal_decode_start(self.lid,"base","known",[0,1],[0],
                                             [i/10 for i in range(14)],component="ffn_out",n_predict=8,capture_bytes=65536)
        for _ in range(1000):
            with self.jobs.lock:
                live=[job for job in self.jobs.jobs.values() if job["process"].poll() is None]
            if live:break
            time.sleep(.005)
        self.assertTrue(live,"No live process found for cancellation")
        self.lab.cancel(started["run_id"])
        for _ in range(1000):
            state=self.lab.status(self.lid,started["run_id"])
            if state["state"]!="running":break
            time.sleep(.01)
        self.assertEqual(state["state"],"cancelled",state)
        self.assertLess(state["completed"],state["total"])
        self.assertTrue(all(job["process"].poll() is not None for job in self.jobs.jobs.values()))
        self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),self.digest)
