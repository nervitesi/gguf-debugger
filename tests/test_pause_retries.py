"""Consumed-pause errors, at-most-once retries and cached control cursors."""
import io
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gguf_debugger.jobs import TraceJobs


class FakeInput(io.BytesIO):
    def __init__(self, owner):
        super().__init__();self.owner=owner;self.messages=[];self.advance=True;self.fail=False

    def write(self,data):
        if self.fail:raise BrokenPipeError("test delivery failure")
        self.messages.append(data);size=super().write(data)
        if not self.advance:return size
        ready=dict(self.owner.job["ready"]);ready["pause_id"]+=1
        text=data.decode()
        if text.startswith("inspect_weights "):
            packet=json.loads(text.split(" ",1)[1])
            ready["weight_view"]={"request_pause":packet["expected_pause"],"graph_epoch":ready["graph_epoch"],
                                  "tensor_id":ready["tensor_id"],"activation_revision":ready["activation_revision"],"rows":[{"weights":[1.0]}]}
        elif text.startswith(("scale ","scale_ids ","scale_channels ")):
            ready["activation_revision"]+=1
        elif ready["pause_kind"]=="token":ready["step"]+=1
        self.owner.job["ready"]=ready;return size


class PauseRetryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.jobs=TraceJobs(None,self.root);self.code=None;self.stream=FakeInput(self)
        trace=self.root/"trace.jsonl";trace.write_text(json.dumps({"tokenizer":{"vocab_size":260}})+"\n")
        ready={"pause_kind":"node","pause_id":0,"step":0,"graph_epoch":1,"tensor_id":7,"activation_revision":0,
               "can_step":False,"can_resume":True,"editable":True,"channel_count":32,"expert_slots":2,"original_expert_count":3}
        self.job={"process":SimpleNamespace(poll=lambda:self.code,stdin=self.stream),"interactive":True,"ready":ready,
                  "last_command_pause":-1,"last_command_step":-1,"started":time.monotonic(),"stop_reason":None,
                  "log":self.root/"trace.log","trace":trace}
        self.jobs.jobs["j"]=self.job

    def test_modify_on_a_consumed_inspection_pause_is_an_explicit_error(self):
        self.jobs.weight_view("j",expected_pause=0)
        with self.assertRaisesRegex(ValueError,"consum|stale|already"):
            self.jobs.node_command("j",0,factor=0)
        self.assertEqual(len(self.stream.messages),1)

    def test_identical_modify_retries_have_receipts_but_conflicting_commands_fail(self):
        first=self.jobs.node_command("j",0,factor=.5,expert_ids=[2])
        repeated=self.jobs.node_command("j",0,factor=.5,expert_ids=[2])
        self.assertFalse(first["command_receipt"]["retry"]);self.assertTrue(repeated["command_receipt"]["retry"])
        self.assertEqual(repeated["command_receipt"]["delivery"],"submitted")
        with self.assertRaisesRegex(ValueError,"consum|conflict|different"):
            self.jobs.node_command("j",0,factor=0,expert_ids=[2])
        with self.assertRaises(ValueError):self.jobs.node_command("j",0,until_token=True)
        self.assertEqual(len(self.stream.messages),1)
        text=self.stream.messages[0].decode();self.assertTrue(text.startswith("scale_channels "))
        packet=json.loads(text.split(" ",1)[1]);self.assertEqual(packet["channel_ranges"],[[0,32]])
        self.assertEqual((packet["expected_pause"],packet["expected_epoch"],packet["expected_tensor_id"]),(0,1,7))

    def test_cache_retry_returns_the_available_control_cursor_after_another_view(self):
        first=self.jobs.weight_view("j",expected_pause=0,row_start=0)
        second=self.jobs.weight_view("j",expected_pause=first["pause_id"],row_start=1)
        cached=self.jobs.weight_view("j",expected_pause=0,row_start=0)
        self.assertTrue(cached["cache_hit"]);self.assertTrue(cached["snapshot_is_current"])
        self.assertEqual(cached["pause_id"],second["pause_id"])
        self.assertEqual(cached["current_pause_id"],second["pause_id"])
        self.assertEqual(cached["snapshot_pause_id"],first["pause_id"])
        self.jobs.node_command("j",cached["pause_id"],factor=0)
        self.assertEqual(len(self.stream.messages),3)
        with self.assertRaises(ValueError):self.jobs.node_command("j",first["pause_id"],factor=0)

    def test_historical_or_already_resuming_snapshot_has_no_control_cursor(self):
        first=self.jobs.weight_view("j",expected_pause=0)
        self.jobs.node_command("j",first["pause_id"],factor=0)
        history=self.jobs.weight_view("j",expected_pause=0)
        self.assertFalse(history["snapshot_is_current"]);self.assertIsNone(history["pause_id"])
        self.assertIsNone(history["current_pause_id"]);self.assertEqual(history["snapshot_pause_id"],1)
        current=self.jobs.weight_view("j",expected_pause=2)
        self.stream.advance=False;self.jobs.node_command("j",current["pause_id"])
        pending=self.jobs.weight_view("j",expected_pause=2)
        self.assertFalse(pending["snapshot_is_current"]);self.assertIsNone(pending["pause_id"])

    def test_cached_snapshot_is_immutable_and_readable_after_process_exit(self):
        first=self.jobs.weight_view("j",expected_pause=0)
        first["weight_view"]["rows"][0]["weights"][0]=99
        cached=self.jobs.weight_view("j",expected_pause=0)
        self.assertEqual(cached["weight_view"]["rows"][0]["weights"],[1.0])
        self.code=0;history=self.jobs.weight_view("j",expected_pause=0)
        self.assertTrue(history["cache_hit"]);self.assertFalse(history["snapshot_is_current"])
        self.assertIsNone(history["pause_id"])

    def test_step_retry_rejects_a_different_forced_token_and_survives_exit(self):
        self.job["ready"].update(pause_kind="token",can_step=True,can_resume=False)
        self.jobs.step("j",0,token_id=3)
        repeated=self.jobs.step("j",0,token_id=3)
        self.assertTrue(repeated["command_receipt"]["retry"])
        for token in (4,None):
            with self.assertRaises(ValueError):self.jobs.step("j",0,token_id=token)
        self.assertEqual(len(self.stream.messages),1)
        self.code=0;completed=self.jobs.step("j",0,token_id=3)
        self.assertEqual(completed["state"],"completed");self.assertTrue(completed["command_receipt"]["retry"])

    def test_continue_retry_cannot_change_its_meaning(self):
        self.jobs.node_command("j",0,until_token=True)
        repeated=self.jobs.node_command("j",0,until_token=True)
        self.assertTrue(repeated["command_receipt"]["retry"])
        with self.assertRaises(ValueError):self.jobs.node_command("j",0,until_token=False)
        self.assertEqual(len(self.stream.messages),1)

    def test_ambiguous_or_failed_deliveries_are_never_resubmitted(self):
        self.stream.fail=True
        with self.assertRaises(ValueError):self.jobs.node_command("j",0,factor=0)
        self.stream.fail=False
        with self.assertRaisesRegex(ValueError,"deliver|closed|failed"):
            self.jobs.node_command("j",0,factor=0)
        self.assertEqual(len(self.stream.messages),0)

    def test_concurrent_identical_retries_send_one_command(self):
        barrier=threading.Barrier(2)
        def call():
            barrier.wait();return self.jobs.node_command("j",0,factor=.5)
        with ThreadPoolExecutor(max_workers=2) as pool:
            answers=list(pool.map(lambda _:call(),range(2)))
        self.assertEqual(len(self.stream.messages),1)
        self.assertEqual(sorted(a["command_receipt"]["retry"] for a in answers),[False,True])

    def test_concurrent_conflicting_commands_cannot_both_be_submitted(self):
        barrier=threading.Barrier(2)
        def call(factor):
            barrier.wait()
            try:return self.jobs.node_command("j",0,factor=factor)
            except ValueError:return "conflict"
        with ThreadPoolExecutor(max_workers=2) as pool:answers=list(pool.map(call,(.25,.5)))
        self.assertEqual(answers.count("conflict"),1);self.assertEqual(len(self.stream.messages),1)

    def test_pending_inspection_reply_cannot_be_overwritten_by_an_edit(self):
        reached=threading.Event();release=threading.Event();original_status=self.jobs.status
        main_thread=threading.get_ident()
        def status(job):
            if threading.get_ident()!=main_thread:
                reached.set();release.wait(2)
            return original_status(job)
        with patch.object(self.jobs,"status",side_effect=status):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending=pool.submit(self.jobs.weight_view,"j",expected_pause=0)
                try:
                    self.assertTrue(reached.wait(2))
                    with self.assertRaisesRegex(ValueError,"pending"):
                        self.jobs.node_command("j",1,factor=0)
                    self.assertEqual(len(self.stream.messages),1)
                finally:release.set()
                view=pending.result(timeout=2)
        self.jobs.node_command("j",view["pause_id"],factor=0)
        self.assertEqual(len(self.stream.messages),2)

    def test_old_receipts_expire_to_an_error_without_resending(self):
        for pause in range(129):self.jobs.node_command("j",pause,factor=.5)
        with self.assertRaisesRegex(ValueError,"consum|stale|expired"):
            self.jobs.node_command("j",0,factor=.5)
        repeated=self.jobs.node_command("j",128,factor=.5)
        self.assertTrue(repeated["command_receipt"]["retry"]);self.assertEqual(len(self.stream.messages),129)
