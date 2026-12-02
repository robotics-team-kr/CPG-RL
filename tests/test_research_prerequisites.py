"""Exercise candidate handoffs with the real service mailbox and temporary run/decision files."""
import subprocess
import unittest

if __package__:
    from . import test_research_queue as fixtures
else:
    import test_research_queue as fixtures
from tools import research_loop as loop, research_queue as queue


class PrerequisiteTests(unittest.TestCase):
    setUp = fixtures.QueueTests.setUp
    write = fixtures.QueueTests.write
    approve = fixtures.QueueTests.approve
    tick = fixtures.QueueTests.tick
    reply = fixtures.QueueTests.reply
    validate = fixtures.QueueTests.validate

    def predecessor(self, name="first", idea="Prior"):
        self.previous = self.work / name
        self.previous.mkdir(exist_ok=True)
        card_file = self.root / f"ideas/{idea}.md"
        self.card = self.write(card_file, idea + " frozen card")
        self.rule = {"run": name, "card": self.card, "gates": ["a", "b", "c"]}
        health = self.write(self.root / "ideas/health.json", {})
        self.authority = dict(self.grant, run=name, idea=idea, card=health, inputs=[self.card])
        self.write(self.previous / "grant.json", self.authority)
        registered = self.root / "state/approved-runs"
        registered.mkdir(exist_ok=True)
        self.write(registered / (name + ".json"), self.authority)
        self.raw = self.write(self.previous / "measurements.json", {"sample": 40, "control": 12, "observed": 13})
        report = self.root / "runs" / name / "report.md"
        report.parent.mkdir(exist_ok=True)
        self.report = self.write(report, "recorded comparisons")
        gates = {k: dict(passed=True, reason="verified comparison", sources=[self.raw]) for k in self.rule["gates"]}
        self.result = dict(run=name, idea=idea, card=self.card, outcome="CLOSED", step=1,
                           gates=gates, sources=[self.raw])
        self.decision = dict(run=name, card=self.card, gates=gates, step=1, action="advance", task="judgment")
        self.settle()
        self.candidate["requires"] = [self.rule]

    def settle(self):
        run = self.previous.name
        phase = self.result["outcome"]
        self.result["decision"] = self.write(self.root / "decisions" / (run + ".json"), self.decision)
        recorded = self.write(self.previous / "result.json", self.result)
        self.write(self.previous / "state.json", dict(run=run, phase=phase, records={"result":recorded, "report":self.report}))
        self.write(self.previous / "settled.json", {"phase":phase})

    def proof(self):
        return queue._prerequisites(self.root, self.work, self.candidate)

    def test_named_decision_and_canonical_sources_required_for_both_outcomes(self):
        self.predecessor()
        self.approve()
        self.assertEqual(queue.requested_gates(self.root, self.work, self.authority), ["a", "b", "c"])
        self.assertEqual(self.proof()[0]["gates"], self.result["gates"])
        self.decision["action"] = "stop"
        self.settle()
        self.assertIsNone(self.proof())
        self.result["outcome"] = "REPORTED"
        self.settle()
        self.assertIsNone(self.proof())
        self.decision["action"] = "goal"
        self.settle()
        self.assertIsNotNone(self.proof())
        self.decision["card"] = self.raw
        self.settle()
        self.assertIsNone(self.proof())
        self.decision["card"] = self.card
        self.result["gates"]["b"]["passed"] = False
        self.settle()
        self.assertIsNone(self.proof())
        self.result["gates"]["b"]["passed"] = True
        self.result["gates"]["c"]["sources"] = [self.report]
        self.settle()
        self.assertIsNone(self.proof())
        self.result["gates"]["c"]["sources"] = [self.raw]
        self.settle()
        (self.root / self.raw["path"]).write_text("changed measurement")
        self.assertIsNone(self.proof())

    def test_missing_gate_wrong_card_run_and_unsettled_run_cannot_dispatch(self):
        self.predecessor()
        original = dict(self.rule)
        for edit in ({"run": "other"}, {"card": self.raw}, {"gates": ["missing"]}):
            with self.subTest(edit=edit):
                self.candidate["requires"] = [dict(original, **edit)]
                self.approve()
                self.assertFalse(self.tick())
                self.assertFalse(self.d.exists())
        self.candidate["requires"] = [original]
        self.approve()
        (self.previous / "settled.json").unlink()
        self.assertFalse(self.tick())
        self.settle()
        (self.root / self.card["path"]).write_text("changed approved revision")
        self.assertFalse(self.tick())
        self.assertFalse(self.d.exists())

    def test_future_candidate_uses_only_activated_card_and_registered_exact_grant(self):
        self.predecessor()
        self.candidate["requires"] = [{"candidate":"future-card", "gates":["a"]}]
        self.approve()
        self.assertEqual(queue.requested_gates(self.root, self.work, self.authority), [])
        self.assertFalse(self.tick())
        name = "future-card"
        handoff = self.work / ("handoff-" + name)
        handoff.mkdir()
        grant = self.write(self.root / "decisions/pinned-grant.json", self.authority)
        prior = dict(id=name, idea=self.authority["idea"], start="ready", grant=grant)
        job = dict(phase="ACTIVATED", run=handoff.name, active_run=self.previous.name, candidate=prior, card=self.card)
        self.write(handoff / "state.json", job)
        intent = dict(run=self.previous.name, grant=grant)
        self.write(handoff / "activation.json", dict(intent, run="other"))
        self.assertFalse(self.tick())
        self.write(handoff / "activation.json", intent)
        self.write(handoff / "state.json", dict(job, card=self.raw))
        self.assertFalse(self.tick())
        self.write(handoff / "state.json", dict(job, phase="REGISTERED", active_run=None))
        self.assertEqual(queue.requested_gates(self.root, self.work, self.authority), [])
        live = dict(self.initial, phase="SCREEN", run_id=self.previous.name, idea_id=self.authority["idea"])
        self.write(self.state, live)
        self.assertEqual(queue.requested_gates(self.root, self.work, self.authority), ["a"])
        self.write(self.state, dict(live, phase="NEEDS_APPROVAL"))
        self.assertEqual(queue.requested_gates(self.root, self.work, self.authority), [])
        self.write(self.state, self.initial)
        self.write(handoff / "state.json", job)
        self.assertEqual(queue.requested_gates(self.root, self.work, self.authority), ["a"])
        self.assertTrue(self.tick())
        received = loop.read(self.d / "state.json")["tasks"][0]["evidence"]["requires"][0]
        self.assertEqual((received["run"], received["card"]), (self.previous.name, self.card))
        self.assertEqual(received["decision"], self.result["decision"])

    def test_stale_or_missing_candidate_does_not_block_unrelated_approved_work(self):
        self.predecessor()
        self.candidate["requires"] = [{"run":"missing", "card":self.card, "gates":["a"]}, self.rule]
        self.approve()
        roster = self.root / "state/approved-candidates.json"
        other = dict(self.candidate, id="unrelated", requires=[self.rule])
        ref = self.write(self.root / "state/candidate-approvals/unrelated.json", other)
        missing = {"path":"state/candidate-approvals/missing.json", "sha256":"0"*64}
        self.write(roster, {"candidates": [missing, *loop.read(roster)["candidates"], ref]})
        self.assertTrue(self.tick())
        self.assertFalse(self.d.exists())
        self.assertTrue((self.work / "handoff-unrelated/state.json").exists())

    def test_readiness_has_independent_receipt_and_rechecks_sources_before_activation(self):
        self.predecessor()
        card = self.write(self.root / "ideas/Idea2.md", "card2")
        self.candidate.update(start="prepare", card=card, readiness=["trace", "bundle", "timing", "b2"])
        self.approve()
        self.write(self.state, dict(self.initial, phase="NEEDS_APPROVAL"))
        self.assertFalse(self.tick())
        self.write(self.state, self.initial)
        self.tick()
        self.assertEqual(loop.read(self.d / "state.json")["tasks"][-1]["kind"], "queue_prepare")
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        self.write(self.root / "fixture.py", "# preparation")
        subprocess.run(["git", "add", "fixture.py"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=t@invalid", "commit", "-qm", "fixture"],
                       cwd=self.root, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        sources = {key:self.write(self.d / (key + ".log"), key + " evidence") for key in self.candidate["readiness"]}
        checks = {k:dict(passed=True, reason="inspected " + k, sources=[v]) for k, v in sources.items()}
        prep = dict(idea="Idea2", card=card, structural=False, implementation="fixture.py", commit=commit,
                    smoke=sources["trace"], requires=self.proof(), checks=checks)
        prepfile = self.d / "prepare.json"
        for bad in (dict(prep, checks={"trace":checks["trace"]}), dict(prep, requires=[])):
            reply = self.reply("worker", "queue_prepare", prepare=self.write(prepfile, bad))
            self.assertEqual(reply["phase"], "WAIT")
        submitted = self.write(prepfile, prep)
        self.reply("worker", "queue_prepare", prepare=submitted)
        self.tick()
        self.reply("scribe", "queue_verify_ready", verified=submitted, facts="checked", checks=checks)
        self.assertFalse(self.tick())
        self.assertEqual(loop.read(self.state), self.initial)
        self.grant.update(commit=commit, inputs=[card])
        self.candidate["grant"] = self.write(self.root / "decisions/authorized-run.json", self.grant)
        self.approve()
        self.tick()
        self.reply("scribe", "queue_register", grant=self.candidate["grant"], facts="authority and checks")
        assignment = loop.read(self.d / "state.json")
        ready_receipt = self.root / assignment["tasks"][-1]["evidence"]["readiness_receipt"]["path"]
        submitted_reply = ready_receipt.read_bytes()
        ready_receipt.write_text("{}")
        self.assertFalse(self.tick())
        self.assertEqual(loop.read(self.state), self.initial)
        ready_receipt.write_bytes(submitted_reply)
        evidence = self.root / sources["timing"]["path"]
        evidence.write_text("stale timing")
        self.assertFalse(self.tick())
        self.assertEqual(loop.read(self.state), self.initial)
        evidence.write_text("timing evidence")
        self.result["gates"]["a"]["reason"] = "different valid judgment"
        self.settle()
        self.assertFalse(self.tick())
        self.result["gates"]["a"]["reason"] = "verified comparison"
        self.settle()
        self.assertTrue(self.tick())
        self.assertEqual(loop.read(self.state)["run_id"], self.grant["run"])
        self.assertEqual(self.checked, [self.grant["run"]])
