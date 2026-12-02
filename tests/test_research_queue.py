"""Operate the real durable role mailbox entirely under a temporary checkout."""
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import research_loop as loop
from tools import research_queue as queue


class QueueTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.work = self.root / "runs/.research-loop"
        self.d = self.work / "handoff-second"
        for name in ("inbox", "ideas", "state/candidate-approvals", "decisions", "runs/.research-loop"):
            (self.root / name).mkdir(parents=True)
        mocks = patch.multiple(loop, ROOT=self.root, WORK=self.work)
        mocks.start()
        self.addCleanup(mocks.stop)
        self.state = self.root / "state/loop.json"
        self.initial = dict(mode="LOOP", phase="IDLE", idea_id=None, run_id=None, iter=17, claude_calls_today=1)
        self.write(self.state, self.initial)
        basis = self.write(self.root / "decisions/source.md", "Existing approval for second")
        self.candidate = dict(id="second", idea="Idea2", start="card", basis=basis)
        self.grant = {"approved": True, "idea": "Idea2", "run": "Idea2-123", "commit": "abc"}
        self.grantpin = self.write(self.root / "decisions/authorized-run.json", self.grant)
        self.checked = []

    def write(self, path, data):
        if isinstance(data, str):
            path.write_text(data)
        else:
            loop.write_json(path, data)
        return loop.pin(path)

    def approve(self, c=None):
        c = c or self.candidate
        ref = self.write(self.root / f"state/candidate-approvals/{c['id']}.json", c)
        self.write(self.root / "state/approved-candidates.json", {"candidates": [ref]})

    def validate(self, g, current):
        self.assertEqual((g["idea"], g["run"]), (current["idea_id"], current["run_id"]))
        self.assertNotEqual(loop.read(self.state)["run_id"], g["run"])
        if "evaluate" in g:
            loop.validate_grant(g, current)
        self.checked.append(g["run"])

    def tick(self, transport="mailbox", dispatcher=None, ready=None, notify=None):
        return queue.poll(self.root, self.work, transport, loop.request, dispatcher or loop.dispatch,
                          self.validate, ready, notify)

    def reply(self, role, kind, result="RESULT: OK", **data):
        s = loop.read(self.d / "state.json")
        task = s["tasks"][-1]
        self.assertEqual((task["owner"], task["kind"]), (role, kind))
        self.tick()
        folder = loop.task_path(self.d, task)
        token = re.search(r"--token (\w+)", (folder / "prompt.md").read_text())[1]
        loop.submit(folder, result, data, token)
        self.tick()
        return loop.read(self.d / "state.json")

    def test_prepare_with_existing_authority_then_activate_once(self):
        self.approve()
        self.tick()
        card = self.write(self.root / "ideas/Idea2.md", "# Idea2\nFrozen approved design")
        self.reply("reviewer", "queue_card", card=card, facts="same scope")
        self.tick()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        (self.root / "fixture.py").write_text("print('verified fixture')\n")
        subprocess.run(["git", "add", "fixture.py"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=t@invalid",
                        "commit", "-qm", "test fixture"], cwd=self.root, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        smoke = self.write(self.d / "implementation.log", "fixture ready")
        prep = self.write(self.d / "prepare.json", dict(idea="Idea2", card=card, commit=commit,
                          implementation="fixture.py", smoke=smoke, structural=True))
        self.reply("worker", "queue_prepare", prepare=prep)
        self.tick()
        self.reply("reviewer", "queue_review", reviewed=prep, facts="structure checked")
        self.assertFalse(self.tick())
        self.assertEqual(loop.read(self.state), self.initial)
        self.assertEqual(loop.read(self.d / "state.json")["phase"], "PREPARED")
        self.grant.update(commit=commit, inputs=[card], decision=self.candidate["basis"], options={},
                          card=self.write(self.root / "ideas/health.json", {"health":{}}), seeds=[1, 2, 3], seed=1,
                          evaluate={"script":loop.pin(self.root / "fixture.py")}, chunk=1, screen=1,
                          full=1, lr=.001, task="mini_cheetah_allgaits")
        self.candidate["grant"] = self.write(self.root / "decisions/authorized-run.json", self.grant)
        self.approve()
        self.tick()
        self.reply("scribe", "queue_register", grant=self.candidate["grant"], facts="matched authorization")
        self.tick()
        self.assertEqual(loop.read(self.state), dict(self.initial, phase="SCREEN", run_id="Idea2-123", idea_id="Idea2"))
        self.assertEqual(loop.read(self.root / "state/approved-runs/Idea2-123.json"), self.grant)
        self.assertFalse(self.tick())
        self.assertEqual(self.checked, ["Idea2-123"])
        ledger = loop.read(self.d / "state.json")
        self.assertEqual(ledger["phase"], "ACTIVATED")
        self.assertEqual(len({t["id"] for t in ledger["tasks"]}), 4)
        self.assertTrue(all(t["reply"]["result"] == "RESULT: OK" for t in ledger["tasks"]))
        self.assertEqual(loop.read(self.work / "budget.json")["gates"], {})

    def test_prior_closure_not_an_idea_name_is_required(self):
        self.candidate.update(start="ready", grant=self.grantpin, after="previous")
        self.approve()
        self.write(self.state, dict(self.initial, run_id="previous", idea_id="old", phase="SCREEN"))
        prev = self.work / "previous"
        prev.mkdir()
        self.write(prev / "state.json", {"run":"previous", "phase":"CLOSED", "next_candidate":"Idea2"})
        self.write(prev / "settled.json", {"phase":"CLOSED"})
        self.assertFalse(self.tick())
        records = {name:self.write(prev / (name + ".txt"), "linked previous") for name in ("report", "result")}
        self.write(prev / "state.json", {"run":"previous", "phase":"CLOSED", "records":records})
        self.candidate["after_phase"] = "REPORTED"
        self.approve()
        self.assertFalse(self.tick())
        self.candidate["after_phase"] = "CLOSED"
        self.approve()
        self.tick()
        self.reply("scribe", "queue_register", grant=self.grantpin, facts="checked")
        self.tick()
        self.assertEqual(loop.read(self.state)["run_id"], "Idea2-123")
        self.assertEqual(loop.read(self.d / "state.json")["predecessor"]["run"], "previous")

    def test_user_hold_other_run_withdrawal_and_collision(self):
        self.candidate.update(start="ready", grant=self.grantpin)
        self.approve()
        self.write(self.state, dict(self.initial, phase="NEEDS_APPROVAL"))
        self.assertFalse(self.tick())
        self.assertFalse(self.d.exists())
        self.write(self.state, self.initial)
        self.tick()
        self.reply("scribe", "queue_register", grant=self.grantpin, facts="checked")
        self.write(self.state, dict(self.initial, phase="FULL", run_id="another"))
        self.assertFalse(self.tick())
        self.write(self.state, self.initial)
        roster = self.root / "state/approved-candidates.json"
        roster.unlink()
        self.assertFalse(self.tick())
        self.approve()
        other = self.root / "state/approved-runs/Idea2-123.json"
        other.parent.mkdir()
        other.write_text("old")
        with self.assertRaisesRegex(ValueError, "Conflicting registered"):
            self.tick()
        self.assertEqual(other.read_text(), "old")
        self.assertEqual(loop.read(self.state), self.initial)

    def test_register_reply_cannot_upgrade_authority(self):
        self.candidate.update(start="ready", grant=self.grantpin)
        self.approve()
        self.tick()
        alternative = self.write(self.root / "decisions/other.json", dict(self.grant, run="other"))
        s = self.reply("scribe", "queue_register", grant=alternative, facts="use this instead")
        self.assertEqual(s["phase"], "WAIT")
        self.assertIn("mismatch", s["tasks"][-1]["correction"])
        self.assertEqual(loop.read(self.state), self.initial)

    def test_restart_redelivers_unacknowledged_role_work(self):
        self.candidate.update(start="ready", grant=self.grantpin)
        self.approve()
        self.tick()
        def send(d, g, s, transport):
            task = s["tasks"][-1]
            folder = loop.task_path(d, task)
            folder.mkdir(parents=True, exist_ok=True)
            loop.write_json(folder / "sent.json", {"attempted":task["id"]})
            return False
        self.tick("herdr", send)
        old = loop.read(self.d / "state.json")["tasks"][-1]
        with patch.object(queue, "SESSION", "restarted"):
            self.tick("herdr", send, ready=lambda role: False)
            self.assertEqual(len(loop.read(self.d / "state.json")["tasks"]), 1)
            self.tick("herdr", send, ready=lambda role: role == "scribe")
            self.tick("herdr", send, ready=lambda role: True)
        tasks = loop.read(self.d / "state.json")["tasks"]
        self.assertEqual(len(tasks), 2)
        self.assertTrue(tasks[0]["superseded"])
        self.assertEqual(tasks[1]["logical_id"], old["id"])
        self.assertEqual(loop.read(self.state), self.initial)

    def test_decline_park_and_card_change_notifications(self):
        self.approve()
        self.tick()
        self.reply("reviewer", "queue_card", result="RESULT: NEEDS_APPROVAL", action="revise_env",
                   reason="Proposed protocol changes frozen scope", question="Approve changed card?")
        deliveries = []
        def notify(d, job, key, body):
            deliveries.append((job, key, body))
            return len(deliveries) > 1
        self.write(self.state, dict(self.initial, phase="NEEDS_APPROVAL"))
        self.tick(notify=notify)
        self.tick(notify=notify)
        self.tick(notify=notify)
        self.assertEqual(len(deliveries), 2)
        self.assertEqual(deliveries[0], deliveries[1])
        self.assertIn("decisions/source.md", deliveries[0][-1])
        self.assertIn("Approve changed card?", deliveries[0][-1])
        s = loop.read(self.d / "state.json")
        self.assertEqual(s["phase"], "PARKED")
        self.assertTrue(s["notice_delivered"])
        self.assertEqual(len(s["tasks"]), 1)

    def test_declined_card_stays_closed_to_execution(self):
        self.approve()
        self.tick()
        self.reply("reviewer", "queue_card", decline=True, reason="Repeated baseline", evidence=self.candidate["basis"])
        for _ in range(2):
            self.assertFalse(self.tick(notify=lambda *args: self.fail("Routine decline notified human")))
        self.assertEqual(loop.read(self.state), self.initial)
        self.assertEqual(loop.read(self.d / "state.json")["phase"], "DECLINED")

    def test_ordered_roster_continues_after_reviewed_decline(self):
        self.approve()
        index = self.root / "state/approved-candidates.json"
        entries = loop.read(index)["candidates"]
        third = dict(self.candidate, id="third", idea="Idea3", start="ready")
        third["grant"] = self.write(self.root / "decisions/I3.json", dict(self.grant, run="I3-a", idea="Idea3"))
        entries.append(self.write(self.root / "state/candidate-approvals/third.json", third))
        self.write(index, {"candidates": entries})
        self.tick()
        self.reply("reviewer", "queue_card", decline=True, reason="duplicate", evidence=self.candidate["basis"])
        self.tick()
        self.d = self.work / "handoff-third"
        self.reply("scribe", "queue_register", grant=third["grant"], facts="checked")
        self.tick()
        self.assertEqual(loop.read(self.state)["run_id"], "I3-a")

    def test_activation_crash_window_is_reconciled(self):
        self.candidate.update(start="ready", grant=self.grantpin)
        self.approve()
        self.tick()
        old = self.reply("scribe", "queue_register", grant=self.grantpin, facts="checked")
        self.tick()
        self.write(self.d / "state.json", old)  # active flag was written, local completion record was lost
        self.tick()
        self.assertEqual(loop.read(self.d / "state.json")["phase"], "ACTIVATED")
        self.assertEqual(self.checked, ["Idea2-123"])
