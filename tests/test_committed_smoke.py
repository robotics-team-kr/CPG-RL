"""Exercise the checkout and runtime receipts with tiny programs, without calling train/Herdr."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import committed_smoke as smoke


class CommittedSmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = (Path(tmp.name) / "operator checkout").resolve()
        self.root.mkdir()
        for folder in ("tools", "state", ".pstack/upstream", "legged_gym/utils"):
            (self.root / folder).mkdir(parents=True)
        shutil.copyfile(smoke.__file__, self.root / smoke.LAUNCHER)
        self.registry = "legged_gym/utils/task_registry.py"
        for pkg in ("legged_gym", "legged_gym/utils"):
            (self.root / pkg / "__init__.py").touch()
        (self.root / self.registry).write_text("LABEL = 'committed'\n")
        (self.root / "train.py").write_text(
            "from legged_gym.utils.task_registry import LABEL\nimport sys\n"
            "print(LABEL)\nif 'fault' in sys.argv: raise ValueError('fixture fault')\n")
        (self.root / "tools/health_check.py").write_text("print('health fixture')\n")
        (self.root / smoke.ENTRY).write_text("print('service fixture')\n")
        self.live = self.root / "state/loop.json"
        self.live.write_text(json.dumps({"panes": {"worker": "w1:p3"}, "phase": "NEEDS_APPROVAL"}))
        self.original = self.live.read_bytes()
        smoke.git(self.root, "init", "-q")
        smoke.git(self.root, "add", "tools", "train.py", "legged_gym")
        smoke.git(self.root, "-c", "user.email=fixture@example.invalid", "-c", "user.name=Fixture",
                  "commit", "-qm", "fixture")
        self.rev = smoke.git(self.root, "rev-parse", "HEAD").decode().strip()
        (self.root / self.registry).write_text("LABEL = 'dirty'\n")
        self.checkout = smoke.prepare(self.root, "proof", self.rev)

    def child(self, entry, receipt, *args):
        argv = smoke.instrument(self.checkout, [sys.executable, "-u", entry, *args], receipt)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, [self.checkout, self.root])),
               "PYTHONDONTWRITEBYTECODE": "1", "HERDR_ENV": "1", "HERDR_PANE_ID": "w1:p5", smoke.REV_ENV: self.rev}
        return subprocess.run(argv, cwd=self.checkout, env=env, capture_output=True, text=True)

    def test_measured_commit_even_when_operator_dirty_and_on_import_path(self):
        d = self.checkout / "runs/.research-loop/b2-loop-proof"
        d.mkdir(parents=True)
        service = self.checkout / ".pstack/service-sources.json"
        self.assertEqual(self.child(smoke.ENTRY, service).returncode, 0)
        for index, subdir in [(1, "chunk"), (2, "chunk"), (2, "smoke"), (3, "chunk")]:
            folder = d / f"attempt-{index:04}" / subdir
            folder.mkdir(parents=True)
            (folder / "launch.json").write_text("{}")
            receipt = folder / "train-sources.json"
            fault = index == 2 and subdir == "chunk"
            command = self.child("train.py", receipt, "fault" if fault else "ok")
            self.assertEqual(command.returncode, int(fault), command.stderr)
            self.assertEqual(command.stdout.strip(), "committed")
            measured = next(p for p in json.loads(receipt.read_text())["sources"] if p["path"] == self.registry)
            self.assertEqual(measured["git_blob"], smoke.git(self.root, "rev-parse", self.rev + ":" + self.registry).decode().strip())
            check = self.child("tools/health_check.py", folder / "health-sources.json")
            self.assertEqual(check.returncode, 0, check.stderr)
        scoped = smoke.source(self.checkout, self.registry, smoke.blobs(self.checkout, self.rev))
        (d / "implementation.json").write_text(json.dumps({"commit": self.rev, "sources": [scoped]}))
        (d / "smoke-result.json").write_text("{}")
        smoke.verify(self.checkout, "proof", self.rev)
        self.assertEqual(self.checkout, smoke.prepare(self.root, "proof", self.rev))
        smoke.verify(self.checkout, "proof", self.rev)
        self.assertEqual(len(json.loads((d / "committed-sources.json").read_text())["processes"]), 9)
        self.assertEqual(self.original, self.live.read_bytes())
        self.assertTrue((self.checkout / ".pstack/upstream").samefile(self.root / ".pstack/upstream"))
        self.assertEqual(json.loads((self.checkout / "state/loop.json").read_text()), {"panes": {"worker": "w1:p3"}})
        self.assertIn("dirty", (self.root / self.registry).read_text())
        (folder / "health-sources.json").unlink()
        with self.assertRaises(FileNotFoundError):
            smoke.verify(self.checkout, "proof", self.rev)

    def test_modified_detached_input_or_reused_original_request_is_rejected(self):
        (self.checkout / self.registry).write_text("LABEL = 'wrong checkout bytes'\n")
        with self.assertRaisesRegex(ValueError, "differs from Git"):
            smoke.prepare(self.root, "proof", self.rev)
        live_run = self.root / "runs/.research-loop/b2-loop-old-request"
        live_run.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "already used"):
            smoke.prepare(self.root, "old-request", self.rev)
        with self.assertRaisesRegex(ValueError, "Invalid smoke request"):
            smoke.prepare(self.root, "../escape", self.rev)

    def test_actual_import_from_operator_checkout_cannot_claim_commit(self):
        (self.checkout / "legged_gym/__init__.py").unlink()
        receipt = self.checkout / "runs/sources.json"
        result = self.child("train.py", receipt)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside checkout", result.stderr)
        self.assertFalse(receipt.exists())
