"""Exercise the dispatcher without executing train, health, Herdr or an experiment."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import research_loop as loop
from tools.health_check import reward_tail


class LoopTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for name in ["state", "inbox", "decisions", "runs"]:
            (self.root / name).mkdir()
        self.d = self.root / "runs/.research-loop/test"
        self.d.mkdir(parents=True)
        mocks = patch.multiple(loop, ROOT=self.root, WORK=self.d.parent)
        mocks.start()
        self.addCleanup(mocks.stop)
        self.g = dict(run="test", idea="dummy", lr=.001, seed=40, seeds=[40, 41, 42], chunk=1, screen=2, full=4)
        self.s = loop.initial(self.g)
        self.cp = self.root / "checkpoint"
        self.cp.write_text("checkpoint")
        self.ref = loop.pin(self.cp)

    def event(self, status="ok", step=1, report=None):
        return dict(status=status, checkpoint=self.ref, step=step, physical="test", report=report)

    def reply(self, result="RESULT: OK", **data):
        self.assertFalse(loop.dispatch(self.d, self.g, self.s, "mailbox"))
        f = loop.task_path(self.d, self.s["tasks"][-1])
        token = re.search(r"--token (\w+)", (f / "prompt.md").read_text())[1]
        with patch.dict(os.environ, {"HERDR_ENV": "", "HERDR_PANE_ID": ""}):
            loop.submit(f, result, data, token)
            loop.submit(f, result, data, token)
        # Simulate restarting the supervisor before it commits this transition.
        old = json.loads(json.dumps(self.s))
        loop.dispatch(self.d, self.g, self.s, "mailbox")
        loop.dispatch(self.d, self.g, old, "mailbox")
        self.assertEqual(self.s, old)

    def check(self, status="ok", step=1, report=None):
        loop.request(self.s, "scribe", "check", self.event(status, step, report))
        self.reply(loop.FIRST[status], facts=f"measured {status}@{step}")

    def report(self, seed=40, passed=True, **more):
        f = self.root / f"report-{seed}.json"
        loop.write_json(f, dict(run_id="test", step=2, seed=seed, passed=passed, checkpoint=str(self.cp),
                                metric="native_metric", control=1.25, value=1.5, **more))
        return loop.pin(f)

    def record(self):
        t = self.s["tasks"][-1]
        spec = t["evidence"]
        report = self.root / spec["report"]
        report.parent.mkdir(parents=True, exist_ok=True)
        refs = [spec["result"], *spec["sources"]]
        if spec.get("decision"):
            refs.append(spec["decision"])
        body = [spec["outcome"], *loop.read(loop.pinned(spec["result"]))["measurements"], *(r["path"] for r in refs)]
        report.write_text("\n".join(body))
        for name in spec["ledgers"]:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            lesson = loop.read(loop.pinned(spec["decision"]))["lesson"] if name == "lessons.md" else ""
            path.write_text(f"{spec['record_id']} {spec['outcome']} {lesson} {spec['report']}\n")
        self.reply(facts="Verified native measurements and linked records", next="Candidate B pending approval")

    def test_recovery_and_independent_receipt(self):
        self.check()
        self.check("crash")
        self.assertEqual(self.s["tasks"][-1]["owner"], "worker")
        self.reply(cause="bad caller option", fix="restore approved arguments")
        self.assertEqual(self.s["phase"], "PROBE")
        with patch.object(loop, "analyze", return_value=self.event("ok")) as probe:
            loop.tick(self.d, self.g, self.s, "mailbox")
            self.assertTrue(probe.call_args.kwargs["probe"])
        self.assertEqual(self.s["tasks"][-1]["owner"], "scribe")
        self.reply(verified=True, facts="checked fix smoke and source SHA")
        self.assertEqual((self.s["phase"], self.s["step"], self.s["good"]), ("TRAIN", 1, self.ref))
        self.assertFalse(list((self.root / "inbox").glob("*result.*")))

    def test_nan_rollback_and_reviewer(self):
        self.check()
        self.check("nan", 2)
        with patch.object(loop, "checkpoint_lr", return_value=.004):
            self.reply(fix="verified optimizer")
        self.assertEqual((self.s["lr"], self.s["step"], self.s["good"]), (.002, 1, self.ref))
        self.check("unstable", 2)
        self.assertEqual(self.s["tasks"][-1]["owner"], "reviewer")
        self.reply(action="revise_env", reason="outside card")
        self.assertEqual(self.s["phase"], "NEEDS_APPROVAL")

    def test_plateau_crash_twice_and_missing_rollback(self):
        for sequence, expected in [(["nan"], "NEEDS_APPROVAL"), (["plateau"], "diagnose"),
                                   (["crash", "crash"], "diagnose")]:
            s = loop.initial(self.g)
            for status in sequence:
                loop.route(s, self.g, self.event(status))
            self.assertEqual(s["phase"] if s["phase"] != "WAIT" else s["tasks"][-1]["kind"], expected)

    def test_promote_close_and_next_candidate(self):
        self.check("ok", 2, self.report())
        self.assertEqual((self.s["phase"], self.s["stage"]), ("TRAIN", "full"))
        self.check("kill", 3, self.report(passed=False))
        self.reply(action="stop", hypothesis="H", reason="card kill", lesson="result")
        self.record()
        self.assertEqual(self.s["phase"], "CLOSED")
        self.assertEqual(loop.read(self.root / "decisions/test.json")["action"], "stop")
        self.assertFalse(list((self.root / "inbox").glob("*result.*")))

    def test_close_rejects_scribe_claim_until_real_records_match(self):
        (self.root/"ideas").mkdir()
        (self.root/"ideas/backlog.md").write_text("old backlog")
        self.check("kill", 1, self.report(passed=False))
        self.reply(action="stop", hypothesis="H", reason="card kill", lesson="tested lesson")
        logical = self.s["tasks"][-1]["id"]
        self.reply(facts="Written", next="ready")
        self.assertEqual(self.s["phase"], "WAIT")
        self.assertEqual(self.s["tasks"][-1]["evidence"]["record_id"], logical)
        self.record()
        self.assertEqual(self.s["phase"], "CLOSED")
        self.assertEqual(set(self.s["records"]["ledgers"]), {"STATUS.md","journal.md","lessons.md","ideas/backlog.md"})

    def test_screen_fail_finding_notifies_once(self):
        report = self.report(passed=False)
        self.check("ok", 2, report)
        self.assertEqual(self.s["tasks"][-1]["kind"], "close")
        self.reply(action="stop", hypothesis="H", reason="card comparison", lesson="result",
                   finding="refuted", question="Test another seed?")
        notice = self.root / "inbox/test-result.json"
        stamp = notice.stat().st_mtime_ns
        loop.alert(self.g, self.s, "refuted", "Test another seed?", [report])
        self.assertEqual(stamp, notice.stat().st_mtime_ns)
        self.assertEqual(loop.read(notice)["evidence"][0]["control"], 1.25)

    def test_goal_needs_three_checked_seeds(self):
        self.check("goal", 2)
        self.assertEqual(self.s["phase"], "CONFIRM")
        self.g["confirm"] = {}
        self.g["confirm"]["script"] = self.ref
        def mock_eval(spec, folder, g, s, seed, checkpoint):
            return loop.pinned(self.report(seed))
        with patch.object(loop, "evaluate", side_effect=mock_eval):
            for _ in range(4):
                loop.tick(self.d, self.g, self.s, "mailbox")
        self.assertFalse((self.root / "inbox/test-result.json").exists())
        self.reply(verified=True, facts="3 seeds checked", question="Accept reproduction?")
        message = loop.read(self.root / "inbox/test-result.json")
        self.assertEqual([x["seed"] for x in message["evidence"]], [40, 41, 42])
        self.assertEqual(self.s["tasks"][-1]["kind"], "record")
        self.record()
        self.assertEqual(self.s["phase"], "REPORTED")

    def named_card(self):
        card = self.root / "ideas/dummy.md"
        card.parent.mkdir()
        card.write_text("fixture scientific card")
        self.g["card"] = loop.pin(card)
        gate_ids = ["comparison", "replication"]
        mock = patch.object(loop.research_queue, "requested_gates", return_value=gate_ids)
        mock.start()
        self.addCleanup(mock.stop)
        return gate_ids

    def test_native_card_review_binds_each_verdict_to_card_and_run_sources(self):
        names = self.named_card()
        native = self.root / "native.json"
        loop.write_json(native, {"comparison": 1.5, "baseline": 1.25})
        raw = loop.pin(native)
        self.g["evaluation"] = {"format": "i1_screen"}
        comparisons = [self.report(i, source=raw) for i in self.g["seeds"]]
        event = dict(status="ok", step=0, raw=raw, seeds=self.g["seeds"], comparisons=comparisons, verdict="review")
        loop.request(self.s, "scribe", "eval_facts", event)
        self.reply(verified=True, facts="Measured 1.5 versus 1.25 in native.json")
        self.assertEqual(self.s["tasks"][-1]["kind"], "eval_judge")
        rows = {k: dict(passed=True, reason="1.5 vs 1.25 in fixture", sources=[raw]) for k in names}
        decision = dict(action="advance", reason="fixture criteria met", lesson="fixture", hypothesis="fixture")
        self.reply(**decision, gates={names[0]: rows[names[0]]})
        self.assertIn("card gate", self.s["tasks"][-1]["correction"])
        rows[names[1]]["sources"] = [comparisons[0]]
        self.reply(**decision, gates=rows)
        self.assertIn("native 63-cell", self.s["tasks"][-1]["correction"])
        rows[names[1]]["sources"] = [raw]
        self.reply(**decision, gates=rows)
        self.record()
        result = loop.read(loop.pinned(self.s["records"]["result"]))
        verdict = loop.read(loop.pinned(result["decision"]))
        self.assertEqual(verdict["action"], "advance")
        self.assertEqual((result["gates"], verdict["gates"]), (rows, rows))
        self.assertEqual(result["card"], self.g["card"])
        self.assertEqual(result["run"], self.s["run"])
        self.assertFalse((self.root / "inbox/test-result.json").exists())

    def test_failed_native_screen_rejects_claimed_advance(self):
        names = self.named_card()
        report = self.report(passed=False)
        self.check("ok", 2, report)
        gates = {k: dict(passed=True, reason="claimed pass", sources=[report]) for k in names}
        self.reply(action="advance", gates=gates, reason="claim", hypothesis="fixture", lesson="fixture")
        self.assertIn("cannot advance", self.s["tasks"][-1]["correction"])
        self.assertFalse((self.d / "result.json").exists())
        self.reply(action="stop", reason="failed screen", hypothesis="fixture", lesson="fixture")
        self.assertNotIn("gates", loop.read(self.d / "result.json"))

    def test_successful_goal_does_not_assume_successor_gates_passed(self):
        names = self.named_card()
        self.g["confirm"] = {"script": self.ref}
        self.check("goal", 2)
        refs = [self.report(seed) for seed in self.g["seeds"]]
        self.s["confirmations"] = refs
        loop.tick(self.d, self.g, self.s, "mailbox")
        self.reply(verified=True, facts="three confirmed seeds", question="Accept reproduction?")
        self.assertEqual(self.s["tasks"][-1]["kind"], "goal_gates")
        gates = {k: dict(passed=i == 0, reason="fixture measured comparison", sources=refs)
                 for i, k in enumerate(names)}
        self.reply(reason="one separate dependency failed", gates=gates)
        self.record()
        result = loop.read(self.d / "result.json")
        self.assertEqual(result["outcome"], "REPORTED")
        self.assertIs(result["gates"]["replication"]["passed"], False)

    def test_goal_extends_existing_result_without_a_second_toast(self):
        reports = [self.report(seed) for seed in self.g["seeds"]]
        self.s["notification"] = loop.alert(self.g, self.s, "supported", "Replicate?", reports[:1])
        with patch.object(loop.research_notify, "deliver", return_value=True) as notify:
            loop.wake(self.d, self.g, self.s, "herdr")
            self.s["notification"] = loop.alert(self.g, self.s, "goal", "Accept?", reports)
            loop.wake(self.d, self.g, self.s, "herdr")
        self.assertEqual(notify.call_count, 1)
        record = loop.read(loop.pinned(self.s["notification"]))
        self.assertEqual(record["finding"], "supported")
        self.assertEqual([row["seed"] for row in record["confirmed_goal"]["evidence"]], self.g["seeds"])

    def test_gate_budget_queue_and_clear_order(self):
        f = self.root / "state/research-budget.json"
        loop.write_json(f, {"total_gates": 19, "idea_gates": {"dummy": 5}, "claude_calls": {loop.today(): 15}})
        self.check()
        self.check("ok")
        self.assertEqual(self.s["phase"], "NEEDS_APPROVAL")
        for i in range(2):
            self.assertFalse(loop.reserve(self.g, {"id": "review"}, "claude"))
        self.assertEqual((self.root / "state/review_queue.md").read_text().count("- review "), 1)
        loop.write_json(f, {"total_gates": 19, "idea_gates": {}, "claude_calls": {}})
        loop.request(self.s, "reviewer", "diagnose", self.event("plateau"))
        calls = []
        def run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"result": {"agent": {"agent": "claude",
                          "agent_status": "idle", "pane_id": "w1:p4"}}}))
        with patch.object(loop, "state", return_value={"panes": loop.ROLES}), patch.object(loop.subprocess, "run", run):
            loop.dispatch(self.d, self.g, self.s, "herdr")
            loop.dispatch(self.d, self.g, self.s, "herdr")
        prompts = [c[-1] for c in calls if c[2] == "prompt"]
        self.assertEqual(prompts[0], "/clear")
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].startswith(f"Read {loop.MODE}/worker.md before anything else."))

    def test_busy_worker_pickup_keeps_single_assignment(self):
        from contextlib import redirect_stdout
        from io import StringIO
        loop.request(self.s, "worker", "repair", self.event("crash"))
        loop.write_json(self.d / "state.json", self.s)
        loop.write_json(self.d / "grant.json", self.g)
        task = self.s["tasks"][-1]
        with self.assertRaises(ValueError):
            loop.pickup("test", task["id"], "scribe")
        with redirect_stdout(StringIO()):
            loop.pickup("test", task["id"], "worker")
            prompt = (loop.task_path(self.d, task) / "prompt.md").read_text()
            loop.pickup("test", task["id"], "worker")
        self.assertEqual(prompt, (loop.task_path(self.d, task) / "prompt.md").read_text())
        self.assertFalse(loop.dispatch(self.d, self.g, self.s, "herdr"))

    def test_invalid_reply_gets_new_owner_task(self):
        loop.request(self.s, "scribe", "check", self.event())
        self.reply()
        t = self.s["tasks"][-1]
        self.assertNotEqual(t["id"], t["previous"])
        self.assertIn("correction", t)
        self.reply(facts="verified")
        self.assertEqual((self.s["phase"], len(self.s["history"])), ("TRAIN", 1))

    def test_no_training_for_pending_state(self):
        with patch.object(loop, "state", return_value={"phase": "NEEDS_APPROVAL", "run_id": "I1-tension"}):
            self.assertIsNone(loop.active_dir())

    def test_partial_launch_never_reruns(self):
        folder = self.d / "process"
        cmd = [sys.executable, "-c", "print('marker')"]
        self.assertEqual(loop.once(folder, "job", cmd), 0)
        self.assertEqual(loop.once(folder, "job", ["nonexistent"]), 0)
        (folder / "job.exit").unlink()
        self.assertIsNone(loop.once(folder, "job", ["nonexistent"]))
        self.assertEqual((folder / "job.log").read_text(), "marker\n")

    def test_subprocess_smoke_with_restarts_and_duplicate_marker(self):
        # These stand-ins only write JSON/text under TemporaryDirectory. Both
        # subprocess boundaries and the rest of the actual supervisor are exercised.
        (self.root / "tools").mkdir()
        (self.root / "train.py").write_text("""
import json,sys
from pathlib import Path
def arg(flag):
    return sys.argv[sys.argv.index(flag)+1]
root=Path('runs')/arg('--run-id')
root.mkdir(exist_ok=True)
(root/'run.json').write_text('{}')
chunks=root/'chunks'
chunks.mkdir(exist_ok=True)
if 'b2-invalid' in sys.argv:
    (root/'crash.txt').write_text('Traceback: invalid gait')
    print('RUN_CRASHED')
    sys.exit(1)
(root/'crash.txt').unlink(missing_ok=True)
start=0
if '--resume' in sys.argv:
    start=max(int(p.stem) for p in chunks.glob('*.json'))
elif '--checkpoint_path' in sys.argv:
    start=int(Path(arg('--checkpoint_path')).read_text())
step=start+int(arg('--max_iterations'))
cp=(root/f'cp-{step}').resolve()
cp.write_text(str(step))
(chunks/f'{step}.json').write_text(json.dumps(dict(start=start,step=step,checkpoint=str(cp))))
print(f'CHUNK_DONE {step}')
print(f'CHUNK_DONE {step}')
print('RUN_FINISHED')
""")
        (self.root / "tools/health_check.py").write_text("""
import json,sys
from pathlib import Path
rid=sys.argv[sys.argv.index('--run-id')+1]
r=Path('runs')/rid
c=max((r/'chunks').glob('*.json'),key=lambda p:int(p.stem))
h=dict(run_id=rid,**json.loads(c.read_text()),status='crash' if (r/'crash.txt').exists() else 'ok')
(r/'health.json').write_text(json.dumps(h))
""")
        self.g.update(fixture=True, options={}, task="fixture", full=2)
        bodies = {"check": {"facts": "read health and markers"}, "repair": {"cause": "bad gait", "fix": "fixed caller"},
                  "verify": {"facts": "read smoke receipt", "verified": True}}
        for _ in range(16):
            phase = self.s["phase"]
            if phase == "DONE":
                break
            if phase == "WAIT":
                ticket = self.s["tasks"][-1]
                expected = loop.FIRST[ticket["evidence"]["status"]] if ticket["kind"] == "check" else "RESULT: OK"
                self.reply(expected, **bodies[ticket["kind"]])
            else:
                before = json.loads(json.dumps(self.s))
                loop.tick(self.d, self.g, self.s, "mailbox")
                loop.tick(self.d, self.g, before, "mailbox")
                self.assertEqual(self.s, before)
            loop.write_json(self.d / "state.json", self.s)
            self.s = loop.read(self.d / "state.json")
        self.assertEqual([e["status"] for e in self.s["history"]], ["ok", "crash", "ok"])
        self.assertEqual(self.s["phase"], "DONE")
        self.assertEqual(len(list(self.d.rglob("train.log"))), 4)
        self.assertTrue(loop.pinned(self.s["history"][1]["crash"]).exists())
        self.assertEqual(self.s["history"][0]["physical"], self.s["history"][2]["physical"])
        self.assertEqual(loop.pinned(self.s["history"][0]["checkpoint"]).read_text(), "1")

    def test_approved_source_and_repair_binding(self):
        import hashlib
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        trainer = self.root / "train.py"
        trainer.write_text("# approved fixture\n")
        subprocess.run(["git", "add", "train.py"], cwd=self.root, check=True)
        commit_cmd = ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@invalid", "commit", "-qm"]
        subprocess.run([*commit_cmd, "fixture"], cwd=self.root, check=True)
        def head():
            return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        self.g.update(commit=head(), approved=True, decision=self.ref, card=self.ref, task="fixture",
                      options={}, inputs=[], evaluate={"script": self.ref})
        loop.write_json(self.root / "state/loop.json", {"idea_id":"dummy", "run_id":"test", "phase":"SCREEN"})
        loop.approved(self.g)
        trainer.write_text("# unapproved modification\n")
        subprocess.run(["git", "add", "train.py"], cwd=self.root, check=True)
        with self.assertRaises(loop.ApprovalError):
            loop.approved(self.g)
        self.assertEqual(loop.pin(trainer)["sha256"], hashlib.sha256(trainer.read_bytes()).hexdigest())
        subprocess.run([*commit_cmd, "fixture repair"], cwd=self.root, check=True)
        folder = self.root / "state/approved-repairs"
        folder.mkdir()
        self.s["repair"] = "repair-1"
        with self.assertRaises(loop.ApprovalError):
            loop.approved(loop.effective_grant(self.g, self.s))
        loop.write_json(folder / "repair-1.json", dict(run="test", base=self.g["commit"], commit=head(),
                                                      approved=True, inputs=[], decision=self.ref))
        loop.approved(loop.effective_grant(self.g, self.s))

    def test_native_projection_preserves_source_and_replays(self):
        native = self.root / "native.py"
        native.write_text("import sys,pathlib,json\np=pathlib.Path(sys.argv[1]);p.mkdir()\n"
                          "(p/'v.json').write_text(json.dumps(dict(pass_card=True, m='lift', b=2, v=3)))\n")
        spec = {"script": loop.pin(native), "args": ["{out}", "{seed}", "{checkpoint}"],
                "native": {"file": "v.json", "fields": {"passed": "pass_card", "metric":"m", "control":"b", "value":"v"}}}
        folder = self.d / "eval"
        output = loop.evaluate(spec, folder, self.g, self.s, 40, self.cp)
        self.assertEqual(loop.evaluate(spec, folder, self.g, self.s, 40, self.cp), output)
        report = loop.read(output)
        self.assertEqual((report["passed"], report["control"], report["seed"]), (True, 2, 40))
        self.assertEqual(loop.read(loop.pinned(report["source"]))["v"], 3)

    def test_no_duplicate_toast_on_supervisor_restart(self):
        self.s["notification"] = loop.alert(self.g, self.s, "discuss", "Proceed?", [self.report()])
        with patch.object(loop.research_notify, "deliver", return_value=True) as post:
            loop.wake(self.d, self.g, self.s, "herdr")
            self.assertEqual(post.call_args.args[2], "discuss")

    def test_archived_b2_markers_and_checkpoint(self):
        archive = Path(__file__).resolve().parents[1] / "runs/b2-smoke-sZsP9cFs"
        if not archive.exists():
            self.skipTest("Local B2 evidence archive absent")
        expected = [["CHUNK_DONE 1", "CHUNK_DONE 2", "RUN_FINISHED"], ["RUN_CRASHED"], ["CHUNK_DONE 3", "RUN_FINISHED"]]
        for name, status, step, markers in zip(["first", "fault", "resume"], ["ok", "crash", "ok"], [2, 2, 3], expected):
            h = loop.read(archive / f"{name}-health.json")
            self.assertEqual(loop.markers(archive / f"{name}.log"), markers)
            self.assertEqual((h["status"], h["step"]), (status, step))
        self.assertEqual(loop.sha(Path(loop.read(archive / "chunks/2.json")["checkpoint"])),
                         (archive / "before-resume.sha256").read_text().split()[0])

    def test_plateau_across_resumes(self):
        from types import SimpleNamespace as Event
        prior = [{"start": n, "step": n + 1} for n in range(19)]
        with patch("tools.health_check.training_metrics", side_effect=lambda c: ({}, [Event(step=c["start"], value=1)], [])):
            rewards = reward_tail([Event(step=19, value=1)], {"start": 19, "step": 20}, prior)
            self.assertEqual([r.step for r in rewards], list(range(20)))


if __name__ == "__main__":
    unittest.main()
