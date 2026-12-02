"""Run one named Herdr B2 smoke from a persistent detached checkout of an exact commit."""
import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "tools/committed_smoke.py"
ENTRY = "tools/research_loop.py"
REV_ENV = "CPG_B2_SMOKE_REV"
SCOPE = ["train.py", "tools", "legged_gym", "resources"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def git(root, *args):
    return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=root)


def store(path, value):
    """Receipts are immutable across a retry."""
    if path.exists():
        check(json.loads(path.read_text()) == value, f"Conflicting receipt: {path}")
    else:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
            json.dump(value, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
        Path(tmp.name).replace(path)


def blobs(root, rev):
    entries = {}
    for record in git(root, "ls-tree", "-rz", rev, "--", *SCOPE).split(b"\0"):
        if record:
            header, name = record.split(b"\t", 1)
            mode, kind, blob = header.split()
            check(kind == b"blob" and mode in {b"100644", b"100755"}, f"Unexpected runtime entry: {name!r}")
            entries[os.fsdecode(name)] = blob.decode()
    return entries


def source(root, name, expected):
    path = root / name
    check(name in expected and path.resolve() == path, f"Uncommitted or external source: {path}")
    data = path.read_bytes()
    git_hash = hashlib.new("sha1" if len(expected[name]) == 40 else "sha256")
    git_hash.update(b"blob " + str(len(data)).encode() + b"\0" + data)
    check(git_hash.hexdigest() == expected[name], f"Source differs from Git: {path}")
    return {"path": name, "git_blob": expected[name], "sha256": hashlib.sha256(data).hexdigest()}


def prepare(root, request, rev):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,48}", request), "Invalid smoke request ID")
    check(re.fullmatch(r"[a-f0-9]{40}", rev) and git(root, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip() == rev,
          "Supply the full commit SHA")
    expected = blobs(root, rev)
    source(root, LAUNCHER, expected)
    check(not any((root / directory / ("b2-loop-" + request)).exists()
                  for directory in ("runs", "runs/.research-loop")), "Request already used in the operator checkout")
    checkout = root / ".pstack/committed-smokes" / request
    check(checkout.resolve() == checkout, "Unexpected smoke checkout link")
    checkout.parent.mkdir(parents=True, exist_ok=True)
    if not checkout.exists():
        git(root, "worktree", "add", "--detach", str(checkout), rev)
    check(Path(os.fsdecode(git(checkout, "rev-parse", "--show-toplevel")).strip()) == checkout and
          git(checkout, "rev-parse", "HEAD").decode().strip() == rev and
          git(checkout, "rev-parse", "--path-format=absolute", "--git-common-dir") ==
          git(root, "rev-parse", "--path-format=absolute", "--git-common-dir"), "Wrong checkout for this request")
    for name in expected:
        source(checkout, name, expected)
    check(not git(checkout, "ls-files", "--others", "--exclude-standard", "-z", "--", *SCOPE),
          "Untracked input under the smoke checkout's runtime paths")
    # Only pane addresses cross over. No live selection, approvals, counters or research ledgers.
    for directory in ("state", "inbox", "runs", ".pstack"):
        path = checkout / directory
        check(path.resolve() == path, f"External smoke output: {path}")
        path.mkdir(exist_ok=True)
    link = checkout / ".pstack/upstream"
    upstream = (root / ".pstack/upstream").resolve(strict=True)
    if not link.is_symlink():
        link.symlink_to(upstream, target_is_directory=True)
    check(link.resolve(strict=True) == upstream, "Unexpected pstack checkout")
    store(checkout / "state/loop.json", {"panes": json.loads((root / "state/loop.json").read_text())["panes"]})
    return checkout


def instrument(root, argv, receipt):
    # sys.executable and interpreter flags stay intact (the trainer uses -u).
    entry = next(i for i, arg in enumerate(argv[1:], 1) if not arg.startswith("-"))
    return [*argv[:entry], str(root / LAUNCHER), "_entry", str(receipt), *argv[entry:]]


def run_entry(receipt, entry, args):
    """Record the actual process' imported project modules, including the injected crash."""
    check(entry in {"train.py", "tools/health_check.py", ENTRY} and Path.cwd() == ROOT,
          "Unexpected instrumented entry or working directory")
    rev = os.environ[REV_ENV]
    expected = blobs(ROOT, rev)
    name = str((ROOT / entry).resolve().relative_to(ROOT))
    sys.path.insert(0, str((ROOT / entry).parent))
    sys.argv = [str(ROOT / entry), *args]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        names = {name, LAUNCHER}
        for module, obj in tuple(sys.modules.items()):
            location = vars(obj).get("__file__") if hasattr(obj, "__dict__") else None
            if not isinstance(location, str):
                continue
            path = Path(location).resolve()
            if module == "legged_gym" or module.startswith("legged_gym.") or module in {
                    "research_loop", "research_eval", "research_notify", "research_queue"}:
                check(path.is_relative_to(ROOT), f"Project module imported from outside checkout: {module} {path}")
            if path.is_relative_to(ROOT):
                names.add(str(path.relative_to(ROOT)))
        if entry == "train.py":
            check("legged_gym/utils/task_registry.py" in names, "Trainer did not load its committed registry")
        trace = {"entry": name, "commit": rev, "sources": [source(ROOT, p, expected) for p in sorted(names)]}
        # An interrupted supervisor may import fewer modules. Only a successful return seals its receipt.
        if entry != ENTRY or sys.exc_info()[0] is None:
            if entry == ENTRY and receipt.exists():
                original = json.loads(receipt.read_text())
                check(original["commit"] == rev and original["entry"] == name and
                      all(item in original["sources"] for item in trace["sources"]), "Changed supervisor on replay")
            else:
                store(receipt, trace)


def verify(checkout, request, rev):
    run = "b2-loop-" + request
    directory = checkout / "runs/.research-loop" / run
    expected = blobs(checkout, rev)
    impl = json.loads((directory / "implementation.json").read_text())
    check(impl["commit"] == rev, "Implementation revision differs from requested commit")
    for ref in impl["sources"]:
        check(source(checkout, ref["path"], expected)["sha256"] == ref["sha256"], "Implementation pin mismatch")
    trains = sorted(directory.glob("attempt-*/*/launch.json"))
    check(len(trains) == 4 and (directory / "smoke-result.json").is_file(), "Missing B2 attempts or Herdr result")
    paths = [(checkout / ".pstack/service-sources.json", ENTRY)]
    for plan in trains:
        paths.extend([(plan.parent / "train-sources.json", "train.py"),
                      (plan.parent / "health-sources.json", "tools/health_check.py")])
    receipts = []
    for path, entry in paths:
        data = path.read_bytes()
        trace = json.loads(data)
        required = {entry, LAUNCHER}
        if entry == "train.py":
            required.add("legged_gym/utils/task_registry.py")
        check(trace["commit"] == rev and trace["entry"] == entry and
              required <= {item["path"] for item in trace["sources"]}, f"Missing runtime sources: {path}")
        for measured in trace["sources"]:
            check(source(checkout, measured["path"], expected) == measured, f"Runtime source mismatch: {path}")
        receipts.append({"path": str(path.relative_to(checkout)), "sha256": hashlib.sha256(data).hexdigest()})
    store(directory / "committed-sources.json", {"run": run, "commit": rev, "checkout": str(checkout),
                                                 "implementation": impl, "processes": receipts})


def main():
    check(os.environ.get("HERDR_ENV") == "1" and os.environ.get("HERDR_PANE_ID") == "w1:p5",
          "Use the existing train pane w1:p5")
    if sys.argv[1:2] == ["_entry"]:
        run_entry(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--at", required=True)
    args = parser.parse_args()
    work = ROOT / "runs/.research-loop"
    work.mkdir(parents=True, exist_ok=True)
    with FileLock(work / "train-service.lock", timeout=0):
        checkout = prepare(ROOT, args.request_id, args.at)
        argv = [str(ROOT / ".venv/bin/python"), "-u", ENTRY, "smoke", "--request-id", args.request_id, "--at", args.at]
        with TemporaryDirectory(prefix="b2-pycache-") as cache:
            env = {**os.environ, REV_ENV: args.at, "PYTHONPATH": str(checkout),
                   "PYTHONPYCACHEPREFIX": cache, "PYTHONNOUSERSITE": "1"}
            subprocess.run(instrument(checkout, argv, checkout / ".pstack/service-sources.json"),
                           env=env, cwd=checkout, check=True)
        verify(checkout, args.request_id, args.at)
        print(f"B2_COMMITTED_OK b2-loop-{args.request_id} {args.at}", flush=True)


if __name__ == "__main__":
    main()
