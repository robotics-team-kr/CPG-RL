"""Foreground service exchange in a disposable PTY and workspace."""
import json
import os
import pty
import select
import shlex
import shutil
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import idle_serve


class IdleServeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.work = self.root / "runs/.research-loop"
        for path in ("state", "tools", "runs/.research-loop"):
            (self.root / path).mkdir(parents=True)
        self.state = self.root / "state/loop.json"
        self.record = dict(mode="LOOP", phase="NEEDS_APPROVAL", run_id=None, panes={"conductor": "w1:p1"})
        self.state.write_text(json.dumps(self.record))
        env = patch.dict(os.environ, HERDR_ENV="1", HERDR_PANE_ID="w1:p1")
        env.start()
        self.addCleanup(env.stop)

    def test_refuse_authorized_work_and_pending_handoff(self):
        self.state.write_text(json.dumps(dict(self.record, run_id="selected")))
        with self.assertRaisesRegex(ValueError, "selected"):
            idle_serve.stop(self.root)
        self.state.write_text(json.dumps(dict(self.record, phase="IDLE")))
        (self.root / "state/approved-candidates.json").write_text('{"candidates":[{}]}')
        with self.assertRaisesRegex(ValueError, "dispatch"):
            idle_serve.stop(self.root)
        self.state.write_text(json.dumps(self.record))
        job = self.work / "handoff-candidate"
        job.mkdir()
        (job / "state.json").write_text('{"phase":"PARKED","card_change":"pending"}')
        with self.assertRaisesRegex(ValueError, "notification"):
            idle_serve.stop(self.root)

    @unittest.skipUnless(shutil.which("lsof") and shutil.which("pgrep"), "Requires service process inspection")
    def test_stop_only_idle_foreground_holder(self):
        script = self.root / "tools/research_loop.py"
        script.write_text(
            "import fcntl, pathlib, time\n"
            "lock = open('runs/.research-loop/train-service.lock','a+')\n"
            "fcntl.flock(lock, fcntl.LOCK_EX)\n"
            "with open('runs/.research-loop/state.lock','w'):\n"
            "    print('BUSY',flush=True)\n"
            "    while not pathlib.Path('release').exists(): time.sleep(.02)\n"
            "print('IDLE',flush=True)\n"
            "time.sleep(30)\n"
        )
        shell, tty = pty.fork()
        if not shell:
            os.chdir(self.root)
            os.execv("/bin/sh", ["sh", "-i"])

        def until(marker):
            data = b""
            deadline = time.monotonic() + 8
            while marker not in data:
                self.assertTrue(select.select([tty], [], [], max(0, deadline - time.monotonic()))[0], data)
                data += os.read(tty, 4096)
            return data

        try:
            os.write(tty, f"{shlex.quote(sys.executable)} tools/research_loop.py serve\n".encode())
            until(b"BUSY")
            with self.assertRaisesRegex(ValueError, "open run"):
                idle_serve.stop(self.root)
            (self.root / "release").touch()
            until(b"IDLE")
            self.assertNotEqual(idle_serve.stop(self.root), shell)
            os.write(tty, b"echo RESUMED-$((8+1))\n")
            until(b"RESUMED-9")
            self.assertEqual(json.loads(self.state.read_text()), self.record)
        finally:
            os.close(tty)
            try:
                os.kill(shell, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(shell, 0)
