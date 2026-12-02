"""Release the original foreground serve on an idle conductor hold before a train-pane smoke."""
import fcntl
import json
import os
import re
import signal
import subprocess
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def idle(root, work):
    state = json.loads((root / "state/loop.json").read_text())
    require(state["mode"] == "LOOP" and state["run_id"] is None, "A run is selected or loop is not waiting")
    roster = root / "state/approved-candidates.json"
    if state["phase"] in {"IDLE", "WAIT_APPROVED"}:
        require(not roster.exists() or json.loads(roster.read_text())["candidates"] == [],
                "The candidate queue can dispatch from this phase")
    else:
        require(state["phase"] == "NEEDS_APPROVAL", "Not on an idle approval hold")
    for path in work.glob("handoff-*/state.json"):
        job = json.loads(path.read_text())
        require(not (job["phase"] == "PARKED" and job.get("card_change") and not job.get("notice_delivered")),
                f"Pending conductor notification: {path}")
    return state["panes"]


def capture(*args):
    return subprocess.check_output(args, text=True).splitlines()


def holder(root, work, lock_path):
    pids = capture("lsof", "-nP", "-t", "--", str(lock_path))
    require(len(pids) == 1 and pids[0].isdigit(), "Expected one service lock owner")
    pid = int(pids[0])
    require(capture("lsof", "-nP", "-a", "-p", str(pid), "-d", "cwd", "-Fn") == [f"p{pid}", "fcwd", f"n{root}"],
            "Service working directory differs")
    proc = capture("ps", "-ww", "-p", str(pid), "-o", "ppid=", "-o", "tty=", "-o", "stat=", "-o", "command=")
    require(len(proc) == 1, "The service exited before inspection")
    parent, tty, status, command = proc[0].strip().split(None, 3)
    script = re.escape(str(root / "tools/research_loop.py"))
    serve = rf"(?:\S*/)?[Pp]ython(?:3(?:\.\d+)?)? (?:\./)?(?:tools/research_loop\.py|{script}) serve(?: --transport herdr)?"
    require("+" in status and re.fullmatch(serve, command), "Lock holder is not the foreground Herdr serve")
    shell = capture("ps", "-ww", "-p", parent, "-o", "tty=", "-o", "command=")
    require(len(shell) == 1, "Parent shell exited")
    shell_tty, argv = shell[0].strip().split(None, 1)
    interactive = r"-?(?:\S*/)?(?:zsh|bash|sh|fish)(?: (?:-[il]+|--login|--interactive))*"
    require(tty == shell_tty and re.fullmatch(interactive, argv), "No waiting interactive shell on train TTY")
    child = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True)
    require(child.returncode == 1, "Service has children or its process tree could not be checked")
    names = capture("lsof", "-nP", "-p", str(pid), "-Fn")
    require(not any(n.startswith(f"n{work}/") and n != f"n{lock_path}" for n in names),
            "Service has an open run, command or handoff")
    return pid


def stop(root):
    work = root / "runs/.research-loop"
    path = work / "train-service.lock"
    # All conductor selection and queue activation use this same lock. Once held,
    # a parked, childless service cannot enter a newly authorized run.
    require(os.environ.get("HERDR_ENV") == "1", "Call from the existing conductor")
    with FileLock(root / "state/loop.json.lock", timeout=0):
        panes = idle(root, work)
        require(os.environ.get("HERDR_PANE_ID") == panes["conductor"], "Call from the existing conductor")
        with path.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise ValueError("Service lock is free; no foreground serve to replace")
        pid = holder(root, work, path)
        idle(root, work)
        os.kill(pid, signal.SIGTERM)
        # Keep selection blocked until the original service has released its lock.
        with FileLock(path, timeout=5):
            pass
    return pid


if __name__ == "__main__":
    try:
        print(f"IDLE_SERVE_STOPPED {stop(ROOT)}", flush=True)
    except (KeyError, OSError, ValueError, subprocess.SubprocessError, TimeoutError) as error:
        raise SystemExit(f"Idle serve handoff: {error}") from error
