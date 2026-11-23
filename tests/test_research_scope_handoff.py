"""Scoped grant issuance through the real queue using a local pane receiver."""
import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import test_research_prerequisites as fixtures
else:
    import test_research_prerequisites as fixtures
from tools import research_loop as loop, research_queue as queue


class ScopeHandoffTests(unittest.TestCase):
    write = fixtures.PrerequisiteTests.write
    approve = fixtures.PrerequisiteTests.approve
    tick = fixtures.PrerequisiteTests.tick
    reply = fixtures.PrerequisiteTests.reply
    predecessor = fixtures.PrerequisiteTests.predecessor
    settle = fixtures.PrerequisiteTests.settle
    proof = fixtures.PrerequisiteTests.proof

    def setUp(self):
        fixtures.PrerequisiteTests.setUp(self)
        self.initial["panes"] = loop.ROLES
        self.write(self.state, self.initial)
        self.predecessor()
        card = self.write(self.root / "ideas/Idea2.md", "fixture: compare x with one frozen metric, two cells")
        self.candidate.update(start="prepare", card=card)
        self.approve()
        row = "| 2 | Idea2 | fixture | x | fixed metric | two cells | stop after screen |"
        self.write(self.root / "ideas/backlog.md", row + "\n")
        ref, = loop.read(self.root / "state/approved-candidates.json")["candidates"]
        self.authority_path = self.root / "configs/loop-execution-scopes/second.json"
        self.authority_path.parent.mkdir(parents=True)
        self.scope_pin = self.write(self.authority_path, {
            "delegation":"conductor_issue_within_scope", "idea":"Idea2", "operator_approval":self.candidate["basis"],
            "candidate":ref, "limits_row_sha256":hashlib.sha256(row.encode()).hexdigest()})
        self.limits = dict(variable="x", measurements="fixed metric", cost="two cells", stop="stop after screen")
        driver = self.write(self.root / "fixture.py", "raise AssertionError('No experiment in queue test')\n")
        for args in (["init", "-q"], ["add", "fixture.py"],
                     ["-c", "user.name=test", "-c", "user.email=t@invalid", "commit", "-qm", "fixture"]):
            subprocess.run(["git", *args], cwd=self.root, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        spec = dict(driver=dict(worktree=".", commit=commit, **driver), argv=["{run}", "{output}"],
                    output="screen/result.json", marker="SCREEN_DONE {run}", format="seed_reports")
        self.plan = dict(run="approved-screen", idea="Idea2", mode="evaluation", commit=commit, inputs=[],
                         seeds=[7], evaluation=spec, card=card)
        self.prep = dict(idea="Idea2", commit=commit, implementation="fixture.py", structural=False, card=card,
                         smoke=driver, requires=self.proof(), scope=self.scope_pin, limits=self.limits, run_plan=self.plan)
        self.prep_ref = self.write(self.root / "prepared.json", self.prep)
        bindir = self.root / "bin"
        bindir.mkdir()
        cli = bindir / "herdr"
        cli.write_text(f"#!{sys.executable}\n" + """
import os, sys, json
from pathlib import Path
verb, pane = sys.argv[2:4]
assert sys.argv[1] == 'agent' and pane == 'w1:p1' and verb in ('get','prompt')
if verb == 'prompt':
    with (Path(__file__).parent/'received').open('a') as f: print(json.dumps(sys.argv[1:]),file=f)
print(json.dumps({'result':{'agent':{'pane_id':pane,'agent':'codex','agent_status':'idle'}}}))
""")
        cli.chmod(0o755)
        self.received = bindir / "received"
        env = patch.dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"])
        env.start()
        self.addCleanup(env.stop)

    def validate(self, g, current):
        loop.validate_grant(g, current)
        self.checked.append(g["run"])

    def prepared(self):
        self.tick()
        self.reply("worker", "queue_prepare", prepare=self.prep_ref)
        self.tick()
        s = self.reply("scribe", "queue_verify_ready", verified=self.prep_ref, checks={}, scope=self.scope_pin,
                       limits=self.limits, facts="verified the native input, measured cost and both cells")
        self.assertEqual(s["phase"], "PREPARED")

    def test_one_delivery_across_restart_then_scribe_registers_exact_issued_grant(self):
        self.prepared()
        self.tick()
        self.tick("herdr")
        with patch.object(queue, "SESSION", "restart"):
            for _ in range(2):
                self.tick("herdr", ready=lambda owner: True)
        calls = [json.loads(line) for line in self.received.read_text().splitlines()]
        self.assertEqual([cmd[:3] for cmd in calls], [["agent", "prompt", "w1:p1"]])
        s = loop.read(self.d / "state.json")
        task = s["tasks"][-1]
        folder = loop.task_path(self.d, task)
        self.assertEqual(loop.read(folder / "delivery.json")["pane"], "w1:p1")
        token = re.search(r"--token (\w+)", calls[0][-1])[1]
        path = self.root / task["evidence"]["grant_path"]
        valid = dict(self.plan, approved=True, decision=self.candidate["basis"])
        data = dict(scope=self.scope_pin, prepare=self.prep_ref, facts="checked original limits against prepared plan")
        with self.assertRaisesRegex(ValueError, "differs from reviewed"):
            loop.submit(folder, "RESULT: OK", dict(data, grant=self.write(path, dict(valid, seeds=[7, 8]))), token)
        self.assertFalse((folder / "reply.json").exists())
        ref = self.write(path, valid)
        for _ in range(2):
            loop.submit(folder, "RESULT: OK", dict(data, grant=ref), token)
        self.tick()
        self.tick()
        self.reply("scribe", "queue_register", grant=ref, facts="matched authority, plan and conductor receipt")
        # Withdraw the separate scope after registration; activation must wait.
        original = self.authority_path.read_bytes()
        self.authority_path.unlink()
        self.assertFalse(self.tick())
        self.assertEqual(loop.read(self.state), self.initial)
        self.authority_path.write_bytes(original)
        self.tick()
        self.tick()
        self.assertEqual(self.checked, ["approved-screen"])
        self.assertEqual(loop.read(self.state)["run_id"], "approved-screen")
        self.assertEqual(loop.read(self.root / "state/approved-runs/approved-screen.json"), valid)
        self.assertEqual(queue._target(self.root, self.work, {"candidate":"second"}), ("approved-screen", self.plan["card"]))
        self.assertEqual(len(self.received.read_text().splitlines()), 1)

    def test_outside_scope_goes_to_existing_card_change_channel_once(self):
        self.tick()
        limits = dict(self.limits, cost="more cells")
        bad = self.write(self.root / "prepared.json", dict(self.prep, limits=limits))
        s = self.reply("worker", "queue_prepare", prepare=bad)
        self.assertEqual(s["phase"], "PARKED")
        notices = []
        for _ in range(3):
            self.tick(notify=lambda *msg: notices.append(msg) or True)
        self.assertEqual(len(notices), 1)
        self.assertIn("cost", notices[0][-1])
        self.assertFalse(self.received.exists())
        self.assertEqual(loop.read(self.state), self.initial)

    def test_previous_preparation_only_gets_worker_comparison_when_delegation_arrives(self):
        authority = self.authority_path.read_bytes()
        self.authority_path.unlink()
        self.tick()
        legacy = {k:v for k, v in self.prep.items() if k not in {"scope", "limits", "run_plan"}}
        old = self.write(self.root/"legacy-prep.json", legacy)
        self.reply("worker", "queue_prepare", prepare=old)
        self.assertFalse(self.tick())
        self.authority_path.write_bytes(authority)
        self.tick()
        task = loop.read(self.d/"state.json")["tasks"][-1]
        self.assertEqual((task["kind"], task["evidence"]["prepare"]), ("queue_prepare", old))
        self.assertEqual(task["evidence"]["execution_scope"]["record"], self.scope_pin)
        self.assertFalse(self.received.exists())

    def test_hold_or_missing_pass_or_separate_authority_cannot_issue(self):
        self.prepared()
        self.write(self.state, dict(self.initial, phase="NEEDS_APPROVAL"))
        self.assertFalse(self.tick("herdr"))
        self.write(self.state, self.initial)
        self.tick()  # The task is assigned; a new hold still prevents its first delivery.
        self.write(self.state, dict(self.initial, phase="PAUSED"))
        self.assertFalse(self.tick("herdr"))
        self.write(self.state, self.initial)
        (self.previous / "settled.json").unlink()
        self.assertFalse(self.tick("herdr"))
        self.settle()
        self.authority_path.unlink()
        self.assertFalse(self.tick("herdr"))
        self.assertEqual(loop.read(self.d / "state.json")["phase"], "WAIT")
        self.assertFalse(self.received.exists())
        self.assertFalse((self.root / "state/approved-runs/approved-screen.json").exists())
