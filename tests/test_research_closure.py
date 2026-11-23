"""Exercise the production serve pass against a temporary repository and local Herdr sink."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import research_loop as loop


class ClosureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.work = self.root / "runs/.research-loop"
        for name in ["bin", "tools", "legged_gym/scripts", "legged_gym/utils", "inbox", "decisions", "ideas",
                     "state/candidate-approvals", "state/grants", "runs/.research-loop"]:
            (self.root / name).mkdir(parents=True)
        for name in ["train.py", "tools/smoke_b2.sh", "tools/health_check.py", "tools/research_loop.py",
                     "tools/research_eval.py", "tools/research_notify.py", "tools/research_queue.py",
                     "legged_gym/scripts/train.py", "legged_gym/utils/task_registry.py"]:
            (self.root / name).write_text("raise AssertionError('Unexpected training in evaluation-only test')\n")
        self.driver = self.root / "tools/screen.py"
        self.driver.write_text("""
import json, sys
from pathlib import Path
run, dest = sys.argv[1:]
p = Path(dest)
p.parent.mkdir(parents=True, exist_ok=True)
if p.exists(): raise RuntimeError('duplicate native SCREEN')
verdict = {'replicate':'goal', 'card-check':'review'}.get(run, 'screen_fail')
rows = [dict(seed=s, metric='native', value=s, control=2, passed=verdict != 'screen_fail') for s in (3, 4, 5)]
p.write_text(json.dumps(dict(run_id=run, results=rows, verdict=verdict)))
print('SCREEN_DONE', run)
""")
        self.basis = self.root / "decisions/test-authority.json"
        self.basis.write_text('{"scope":"temporary test only"}')
        self.card = self.root / "ideas/test.md"
        self.card.write_text("fixture")
        (self.root / "ideas/backlog.md").write_text("fixture list\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "fixture")
        self.head = self.git("rev-parse", "HEAD").strip()
        env = self.root / "bin"
        (env / "git").symlink_to(shutil.which("git"))
        cli = env / "herdr"
        cli.write_text(f"#!{sys.executable}\n" + """
import json, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
args = sys.argv[1:]
if args[:2] in (['agent','get'], ['agent','prompt'], ['agent','wait']):
    pane = args[2]
    if args[1] == 'prompt':
        with (root/'prompts.jsonl').open('a') as f: print(json.dumps(args), file=f)
    result = {'agent': {'pane_id':pane, 'agent_status':'idle', 'agent':'claude' if pane=='w1:p4' else 'codex'}}
elif args[:2] == ['notification','show']:
    mode = (root/'sink-mode').read_text() if (root/'sink-mode').exists() else 'shown'
    with (root/'sink.jsonl').open('a') as f: print(json.dumps(args), file=f)
    if mode=='timeout':
        print(json.dumps({'error':{'code':'timeout'}})); sys.exit(1)
    result = {'shown':mode=='shown', 'reason':mode}
else:
    raise AssertionError(args)
print(json.dumps({'result':result}))
""")
        cli.chmod(0o755)
        for ctx in [patch.multiple(loop, ROOT=self.root, WORK=self.work), patch.object(loop, "plugin_ready"),
                    patch.dict(os.environ, {"PATH":str(env)})]:
            ctx.start()
            self.addCleanup(ctx.stop)
        loop.write_json(self.root/"state/loop.json", dict(mode="LOOP", phase="IDLE", run_id=None, panes=loop.ROLES))
        self.ticks = 0

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def candidate(self, run, after=None):
        grant = dict(mode="evaluation", approved=True, run=run, idea=run, commit=self.head,
                     decision=loop.pin(self.basis), card=loop.pin(self.card), inputs=[], seeds=[3, 4, 5],
                     evaluation=dict(format="seed_reports", argv=["{run}", "{output}"], marker="SCREEN_DONE {run}",
                                     output="screen/result.json", driver=dict(worktree=".", commit=self.head,
                                     path="tools/screen.py", sha256=loop.sha(self.driver))))
        file = self.root/f"state/grants/{run}.json"
        loop.write_json(file, grant)
        entry = dict(id=run, idea=run, start="ready", basis=loop.pin(self.basis), grant=loop.pin(file))
        if after:
            entry["after"] = after
        candidate = self.root/f"state/candidate-approvals/{run}.json"
        loop.write_json(candidate, entry)
        return loop.pin(candidate)

    def answer_roles(self, delay=0):
        self.ticks += 1
        self.assertLess(self.ticks, 70, "Unexpected stalled handoff")
        for path in self.work.glob("*/state.json"):
            s = loop.read(path)
            if s["phase"] != "WAIT":
                continue
            task = s["tasks"][-1]
            f = loop.task_path(path.parent, task)
            if not (f/"delivery.json").exists() or (f/"reply.json").exists():
                continue
            ev = task["evidence"]
            result = "RESULT: OK"
            data = {"facts":"verified fixture measurements"}
            if task["kind"] == "queue_register":
                data["grant"] = ev["grant"]
            elif task["kind"] == "record":
                outcome = loop.read(loop.pinned(ev["result"]))
                refs = [ev["result"], *ev["sources"]]
                if ev.get("decision"):
                    refs.append(ev["decision"])
                report = self.root/ev["report"]
                report.write_text("\n".join([ev["outcome"], *outcome["measurements"], *[r["path"] for r in refs]]))
                for name in ev["ledgers"]:
                    with (self.root/name).open("a") as stream:
                        print(ev["record_id"], ev["outcome"], ev["report"], "fixture lesson", file=stream)
                data["next"] = "inspect approved roster"
            elif task["kind"] == "check":
                result = loop.FIRST[ev["status"]]
            elif task["kind"] == "repair":
                data.update(cause="fixture gait injection", fix="remove invalid gait")
            elif task["kind"] in {"eval_facts", "confirm", "verify"}:
                data.update(verified=True, question="Accept reproduced fixture?")
            elif task["kind"] == "close":
                data.update(action="stop", reason="screen failed", hypothesis="fixture", lesson="fixture lesson")
            elif task["kind"] == "eval_judge":
                gates = loop.read(f/"task.json")["gate_ids"]
                data.update(action="advance", reason="fixture card comparisons passed", hypothesis="fixture",
                            lesson="fixture lesson", gates={k:dict(passed=True, reason="s3=3 vs control 2",
                            sources=[ev["raw"]]) for k in gates})
            else:
                self.fail(task["kind"])
            cmd = (f/"prompt.md").read_text()
            loop.submit(f, result, data, re.search(r"--token (\w+)", cmd)[1])

    def test_serve_closes_then_activates_successor_and_delivers_once(self):
        roster = [self.candidate("screening"), self.candidate("replicate", after="screening")]
        loop.write_json(self.root/"state/approved-candidates.json", {"candidates":roster})
        with patch.object(loop.time, "sleep", self.answer_roles):
            for _ in range(28):
                loop.serve_once("herdr")
                self.answer_roles()
        for run, phase in (("screening","CLOSED"), ("replicate","REPORTED")):
            s = loop.read(self.work/run/"state.json")
            self.assertEqual(s["phase"], phase)
            self.assertIn("report", s["records"])
            self.assertTrue((self.work/run/"settled.json").is_file())
            self.assertEqual(loop.read(self.work/run/"evaluation/result.json")["step"], 0)
        self.assertIn("replicate", (self.root/"journal.md").read_text())
        self.assertIn("screening", (self.root/"lessons.md").read_text())
        self.assertIn("replicate", (self.root/"STATUS.md").read_text())
        notices = (self.root/"sink.jsonl").read_text().splitlines()
        self.assertEqual(len(notices), 1)
        self.assertIn("replicate/goal", notices[0])
        self.assertIn("s5 native 5 / control 2", notices[0])
        self.assertIn("Accept reproduced fixture?", notices[0])
        self.assertTrue((self.work/"replicate/notifications/goal/delivered.json").is_file())
        self.assertFalse(list(self.work.glob("*/attempt-*/chunk/train.log")))

    def test_future_card_reference_drives_actual_role_review_then_activates_successor(self):
        self.card = self.root / "ideas/card-check.md"
        self.card.write_text("compare the fixture measurement to its control")
        prior = self.candidate("card-check")
        successor = self.candidate("replicate")
        file = loop.pinned(successor)
        approved = loop.read(file)
        approved["requires"] = [{"candidate":"card-check", "gates":["compare-to-control"]}]
        loop.write_json(file, approved)
        loop.write_json(self.root/"state/approved-candidates.json", {"candidates":[prior, loop.pin(file)]})
        with patch.object(loop.time, "sleep", self.answer_roles):
            for _ in range(28):
                loop.serve_once("herdr")
                self.answer_roles()
        closure = loop.read(self.work/"card-check/result.json")
        handed = loop.read(self.work/"handoff-replicate/state.json")
        self.assertEqual((handed["phase"], handed["active_run"]), ("ACTIVATED", "replicate"))
        proof, = handed["requires"]
        self.assertEqual((closure["gates"], proof["decision"], proof["run"]),
                         (proof["gates"], closure["decision"], "card-check"))
        self.assertEqual(loop.read(loop.pinned(proof["decision"]))["action"], "advance")
        self.assertEqual(proof["card"], loop.pin(self.card))
        self.assertFalse((self.root/"inbox/card-check-result.json").exists())

    def test_hidden_toast_falls_back_to_conductor_and_timeout_is_not_resent(self):
        d = self.work/"fake"
        (self.root/"sink-mode").write_text("disabled")
        clock = iter([0, 0, 11, 11, 11])
        for _ in range(3):
            loop.research_notify.deliver(d, "fake", "refuted", "decision?", loop.once, lambda:True, lambda:next(clock))
        self.assertEqual(loop.read(d/"notifications/refuted/delivered.json")["channel"], "conductor")
        self.assertEqual(len((self.root/"prompts.jsonl").read_text().splitlines()), 1)
        (self.root/"sink-mode").write_text("timeout")
        for _ in range(2):
            self.assertFalse(loop.research_notify.deliver(d, "fake", "discuss", "another?", loop.once, lambda:True))
        self.assertTrue((d/"notifications/discuss/uncertain.json").is_file())
        self.assertEqual(len((self.root/"sink.jsonl").read_text().splitlines()), 2)

    def test_autodispatched_smoke_cli_replay_validates_receipts_without_relaunch(self):
        (self.root/"train.py").write_text("""
from pathlib import Path
import json, sys
def arg(k): return sys.argv[sys.argv.index(k)+1]
d = Path('runs')/arg('--run-id')
c = d/'chunks'
c.mkdir(parents=True, exist_ok=True)
with Path('train-calls').open('a') as f: print(arg('--run-id'), file=f)
if 'b2-invalid' in sys.argv:
    (d/'crash.txt').write_text('fixture invalid gait')
    print('RUN_CRASHED'); sys.exit(1)
(d/'crash.txt').unlink(missing_ok=True)
start = int(Path(arg('--checkpoint_path')).read_text()) if '--checkpoint_path' in sys.argv else len(list(c.glob('*.json')))
step = start+1
cp = (d/f'cp{step}').resolve()
cp.write_text(str(step))
(c/f'{step}.json').write_text(json.dumps(dict(start=start,step=step,checkpoint=str(cp))))
print('CHUNK_DONE',step); print('RUN_FINISHED')
""")
        (self.root/"tools/health_check.py").write_text("""
import json,sys
from pathlib import Path
rid=sys.argv[sys.argv.index('--run-id')+1]; d=Path('runs')/rid
row=json.loads(max((d/'chunks').glob('*.json')).read_text())
(d/'health.json').write_text(json.dumps(dict(**row,run_id=rid,status='crash' if (d/'crash.txt').exists() else 'ok')))
""")
        self.git("add","train.py","tools/health_check.py")
        self.git("-c","user.name=fixture","-c","user.email=fixture@invalid","commit","-qm","smoke fixtures")
        head = self.git("rev-parse","HEAD").strip()
        argv = ["research_loop.py","smoke","--at",head,"--request-id","isolated"]
        with patch.object(loop, "pane"), patch.object(loop.time, "sleep", self.answer_roles), patch.object(sys, "argv", argv):
            loop.main()
            d = self.work/"b2-loop-isolated"
            before = (d/"smoke-result.json").read_bytes()
            loop.main()
            self.assertEqual((d/"smoke-result.json").read_bytes(), before)
            self.assertEqual(len((self.root/"train-calls").read_text().splitlines()), 4)
            self.assertEqual(loop.read(d/"implementation.json")["commit"], head)
            evidence = loop.read(d/"smoke-result.json")
            self.assertEqual(evidence["worker"]["pane"], "w1:p3")
            self.assertEqual(len(evidence["replies"]), 5)
            self.assertFalse((self.root/"sink.jsonl").exists())
            loop.pinned(evidence["final_health"]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed input"):
                loop.main()

    def test_routine_hold_is_quiet_and_card_change_reaches_sink_once(self):
        g = {"run": "blocked", "idea": "blocked", "card": loop.pin(self.card)}
        d = self.work/g["run"]
        s = dict(phase="NEEDS_APPROVAL", step=0, run="blocked", tasks=[], history=[])
        self.assertTrue(loop.wake(d, g, s, "herdr"))
        self.assertFalse((self.root/"sink.jsonl").exists())
        loop.card_change(s, g, {"id":"blocked-02", "step":0},
                         {"reason":"criterion requires a changed card","question":"Change the frozen rule?"})
        for _ in range(2):
            self.assertTrue(loop.wake(d, g, s, "herdr"))
        requests = (self.root/"sink.jsonl").read_text().splitlines()
        self.assertEqual(len(requests), 1)
        self.assertIn("Change the frozen rule?", requests[0])
        self.assertIn("ideas/test.md", requests[0])

    def test_named_smoke_is_fresh_pinned_and_has_one_identity_on_replay(self):
        old = self.work/"b2-loop-finished"
        old.mkdir()
        loop.write_json(old/"state.json", {"phase":"DONE"})
        loop.write_json(self.work/"smoke-active.json", {"run":old.name})
        with patch.object(loop, "transport_ready", return_value=False):
            with self.assertRaisesRegex(ValueError, "idle"):
                loop.smoke_dir("closure-test", self.head)
        d = loop.smoke_dir("closure-test", self.head)
        self.assertNotEqual(old, d)
        g = loop.read(d/"grant.json")
        with patch.object(loop, "tick", side_effect=lambda d,g,s,t:s.update(phase="DONE") or True):
            loop.service(d, g, "herdr", True)
        self.assertEqual(loop.read(d/"implementation.json")["commit"], self.head)
        self.assertEqual(loop.smoke_dir("closure-test", self.head), d)
        with self.assertRaisesRegex(ValueError,"automatic"):
            loop.pickup(g["run"], "ignored", "worker")
        self.assertEqual(len(list(self.work.glob("b2-loop-*"))), 2)
