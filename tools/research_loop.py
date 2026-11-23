"""Run one approved research card from the train pane. See RESEARCH_LOOP.md."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from filelock import FileLock

from legged_gym.run_files import publish, write_json

if __package__:
    from . import research_eval, research_notify, research_queue
else:
    import research_eval
    import research_notify
    import research_queue

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/.research-loop"
PLUGIN = ROOT / ".pstack/upstream/harness/pstack/claude-code"
MODE = PLUGIN / "skills/poteto-mode"
REV = "7a583913eb1b8d1a0ee76753d1a2cf072e7b54f9"
ACTIVE = {"SCREEN", "FULL", "CONFIRM", "L4", "L5", "L6", "CHECK", "GATE", "RUNNING"}
ROLES = {"conductor": "w1:p1", "scribe": "w1:p2", "worker": "w1:p3", "reviewer": "w1:p4", "train": "w1:p5"}
TERMINAL = {"DONE", "CLOSED", "REPORTED", "NEEDS_APPROVAL"}
FIRST = {"ok": "RESULT: OK", "goal": "RESULT: OK", **{
    k: f"RESULT: ANOMALY {k}" for k in ("nan", "unstable", "plateau", "kill", "crash")}}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned(ref):
    p = (ROOT / ref["path"]).resolve(strict=True)
    require(p.is_relative_to(ROOT) and sha(p) == ref["sha256"], f"changed input: {p}")
    return p


def pin(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}


def pane(role):
    require(os.environ.get("HERDR_ENV") == "1" and os.environ.get("HERDR_PANE_ID") == ROLES[role],
            f"Run this command on the existing {role} pane {ROLES[role]}")


def plugin_ready():
    git = ["git", "-C", str(PLUGIN)]
    require((MODE / "worker.md").is_file(), "Run bash tools/pstack_project.sh in this checkout")
    require(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == REV
            and not subprocess.check_output([*git, "status", "--porcelain", "--", "."]),
            "pstack checkout differs from the verified revision")


def state():
    return read(ROOT / "state/loop.json")


def today():
    return datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat()


class ApprovalError(ValueError):
    pass


def effective_grant(g, s):
    # A commit alone grants no permission to execute a worker patch.
    if s.get("repair"):
        amendment = ROOT / "state/approved-repairs" / (s["repair"] + ".json")
        if amendment.exists():
            fix = read(amendment)
            require(fix["run"] == g["run"] and fix["base"] == g["commit"] and fix["approved"] is True,
                    "Invalid repair authorization")
            pinned(fix["decision"])
            return {**g, "commit": fix["commit"], "inputs": fix["inputs"]}
    return g


def approved(g):
    try:
        validate_grant(g)
    except (ValueError, KeyError, OSError) as error:
        raise ApprovalError(str(error)) from error


def validate_grant(g, current=None):
    current = state() if current is None else current
    require(current.get("idea_id") == g["idea"] and current.get("run_id") == g["run"]
            and current.get("phase") in ACTIVE, "Conductor has no active approval for this run")
    require(g["approved"] is True and g["run"] == Path(g["run"]).name and NAME.fullmatch(g["run"]),
            "Invalid grant")
    require(g.get("idea") != "I1-tension" or g.get("mode") == "evaluation", "Frozen I1 requires evaluation-only approval")
    if g.get("mode") == "evaluation":
        research_eval.validate(ROOT, g)
        return
    allowed = {"approved", "idea", "run", "commit", "decision", "card", "inputs", "options", "task", "seed",
               "seeds", "chunk", "screen", "full", "lr", "evaluate", "confirm", "baseline"}
    require(not set(g) - allowed, "Unrecognized grant fields")
    if "baseline" in g:
        base = g["baseline"]
        require(set(base) <= {"checkpoint", "config", "step", "physical", "health"}, "Unknown baseline field")
        if base.get("physical"):
            require(NAME.fullmatch(base["physical"]), "Unsafe baseline run id")
            original = ROOT / "runs" / base["physical"]
            saved_health = read(pinned(base["health"]))
            require(read(original / "run.json")["task"] == g["task"] and saved_health["status"] == "ok"
                    and saved_health["run_id"] == base["physical"] and saved_health["step"] == base["step"] and
                    Path(saved_health["checkpoint"]) == pinned(base["checkpoint"]), "Unverified resume checkpoint")
        checkpoint = pinned(g["baseline"]["checkpoint"])
        require(pinned(g["baseline"]["config"]) == checkpoint.parent / "run_config.json", "Wrong resolved config")
        import torch

        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(saved["infos"]["legged_gym"]["next_iteration"] == g["baseline"]["step"] < g["screen"],
                "Wrong baseline step or screen cap")
    pinned(g["decision"])
    pinned(g["card"])
    require(g["commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "Approved source commit changed")
    paths = {item["path"] for item in g["inputs"]}
    source_paths = ["train.py", "legged_gym", "resources", "tools/health_check.py", "tools/research_loop.py"]
    dirty = subprocess.check_output(["git", "diff", "--name-only", "-z", "HEAD", "--", *source_paths], cwd=ROOT)
    dirty += subprocess.check_output(["git", "ls-files", "-zo", "--exclude-standard", "--", *source_paths], cwd=ROOT)
    require(all(os.fsdecode(path) in paths for path in dirty.split(b"\0") if path),
            "Approve the actual dirty trainer inputs or use the approved worktree")
    for item in g["inputs"]:
        if item["sha256"] is None:
            missing = (ROOT / item["path"]).resolve()
            require(missing.is_relative_to(ROOT) and not missing.exists(), "Expected input deletion changed")
        else:
            pinned(item)
    require("evaluate" in g, "A real SCREEN requires an approved evaluator")
    for stage in ("evaluate", "confirm"):
        if stage in g:
            pinned(g[stage]["script"])
            require(g[stage].get("when", "stage_end") in {"stage_end", "each_chunk"}, "Unknown evaluation cadence")
    require(0 < g["chunk"] <= g["screen"] <= g["full"] and g["lr"] > 0, "Invalid card budgets")
    require(math.isfinite(g["lr"]), "Nonfinite LR")
    require(len(g["seeds"]) == len(set(g["seeds"])) == 3 and all(type(x) is int for x in g["seeds"]), "Three approved seeds required")
    require(g["seed"] in g["seeds"], "Primary seed missing")
    require(all(key in {"rl_device", "num_envs", "num_threads", "torch_threads", "observation", "coupling",
                        "gait", "randomize_geometry", "clearance_range"} for key in g["options"]),
            "Unsupported train option in grant")


def initial(g):
    baseline = g.get("baseline")
    step = baseline["step"] if baseline else 0
    return dict(run=g["run"], idea=g["idea"], phase="EVALUATE" if g.get("mode") == "evaluation" else "TRAIN", n=1, step=step,
                good=baseline["checkpoint"] if baseline else None, lr=g.get("lr"),
                bad=0, crashes=0, stage="screen", physical=baseline.get("physical") if baseline else None,
                confirmations=[], tasks=[], history=[], ticket=0)


def jobdir(d, s):
    return d / f"attempt-{s['n']:04d}"


def train_args(g, s, physical, count, probe=False, auto=False):
    argv = [sys.executable, "-u", "train.py", "--run-id", physical, "--task", g["task"], "--headless",
            "--max_iterations", str(count), "--chunk-size", str(count), "--seed", str(g["seed"])]
    for name, val in g["options"].items():
        if val is not False:
            argv += ["--" + name]
            if val is not True:
                argv += [str(x) for x in (val if isinstance(val, list) else [val])]
    if auto:
        argv += ["--resume", "auto"]
    elif s["good"]:
        argv += ["--checkpoint_path", str(pinned(s["good"]))]
    if s.get("override") or not s["good"]:
        argv += ["--learning_rate", str(s["lr"])]
    if g.get("fixture") and s["n"] == 2 and not probe:
        argv += ["--gait", "b2-invalid"]
    return argv


def once(folder, name, argv):
    """Inherit the lock into the subprocess. A lost parent never relaunches an uncertain command."""
    folder.mkdir(parents=True, exist_ok=True)
    output, receipt = folder / (name + ".log"), folder / (name + ".exit")
    with (folder / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            return int(receipt.read_text())
        if output.exists():
            # A process whose exit was lost must be reconciled against its durable artifacts.
            return None
        with output.open("xb") as log:
            proc = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        publish(receipt, str(proc.returncode))
        return proc.returncode


def markers(path):
    return [x for x in path.read_text(errors="replace").splitlines()
            if re.fullmatch(r"CHUNK_DONE [0-9]+|RUN_(?:FINISHED|CRASHED)", x)]


def evaluate(spec, folder, g, s, seed, checkpoint):
    output = folder / "report.json"
    substitutions = {"{report}": str(output), "{out}": str(folder / "native"), "{checkpoint}": str(checkpoint),
                     "{seed}": str(seed), "{run}": g["run"], "{step}": str(s["step"])}
    args = [substitutions.get(x, x) for x in spec["args"]]
    destination = "{out}" if "native" in spec else "{report}"
    require({destination, "{seed}", "{checkpoint}"}.issubset(spec["args"]),
            "Evaluation must bind output, seed and checkpoint")
    argv = [sys.executable, str(pinned(spec["script"])), *args]
    folder.mkdir(parents=True, exist_ok=True)
    inputs = folder / "input.json"
    provenance = dict(run=g["run"], step=s["step"], seed=seed, checkpoint=pin(checkpoint), script=spec["script"], argv=argv)
    require(not inputs.exists() or read(inputs) == provenance, "Conflicting evaluation request")
    if not inputs.exists():
        write_json(inputs, provenance)
    code = once(folder, "eval", argv)
    require(code in (0, None), f"Evaluation failed: {folder}")
    if "native" in spec:
        projection = spec["native"]
        native_root = (folder / "native").resolve()
        source = (native_root / projection["file"]).resolve(strict=True)
        require(source.is_relative_to(native_root), "Native report outside evaluation output")
        raw = read(source)
        result = dict(run_id=g["run"], step=s["step"], seed=seed, checkpoint=str(checkpoint), source=pin(source))
        require({"passed", "metric", "control", "value"} <= set(projection["fields"]) and
                not set(result).intersection(projection["fields"]), "Invalid native field mapping")
        for key, dotted in projection["fields"].items():
            value = raw
            for part in dotted.split("."):
                value = value[int(part)] if isinstance(value, list) else value[part]
            result[key] = value
        write_json(output, result)
    require(output.is_file(), f"Evaluation incomplete: {folder}")
    report = read(output)
    require((report["run_id"], report["step"], report["seed"], Path(report["checkpoint"]).resolve()) ==
            (g["run"], s["step"], seed, checkpoint) and type(report["passed"]) is bool, "Mismatched evaluator evidence")
    return output


def analyze(d, g, s, probe=False):
    folder = jobdir(d, s) / ("smoke" if probe else "chunk")
    physical = (g["run"] if s["n"] == 1 and not probe else f"{g['run']}-a{s['n']:04d}") + ("-smoke" if probe else "")
    # Persist the selected lineage before starting. A replay must not reselect it
    # using chunks that this same invocation may already have published.
    folder.mkdir(parents=True, exist_ok=True)
    launch = folder / "launch.json"
    if launch.exists():
        plan = read(launch)
    else:
        auto = False
        if not probe and s.get("physical") and not s.get("fork"):
            parent = ROOT / "runs" / s["physical"]
            chunks = sorted((parent / "chunks").glob("[0-9]*.json"), key=lambda p: int(p.stem))
            if chunks and read(chunks[-1])["checkpoint"] == str(pinned(s["good"])):
                physical, auto = s["physical"], True
        if not auto:
            require(not (ROOT / "runs" / physical).exists(), f"Physical run already exists: {physical}")
        count = 1 if probe else min(g["chunk"], g[s["stage"]] - s["step"])
        require(count > 0, "No additional iterations approved")
        plan = dict(physical=physical, count=count, argv=train_args(g, s, physical, count, probe, auto))
        write_json(launch, plan)
    physical, count = plan["physical"], plan["count"]
    run = ROOT / "runs" / physical
    train_cmd = plan["argv"]
    trace_commit = g.get("fixture") and os.environ.get("CPG_B2_SMOKE_REV")
    if trace_commit:
        require(trace_commit == g["revision"], "Smoke instrumentation revision changed")
        from tools.committed_smoke import instrument
        train_cmd = instrument(ROOT, train_cmd, folder / "train-sources.json")
    code = once(folder, "train", train_cmd)
    seen = markers(folder / "train.log")
    step = s["step"] + count
    done = (set(seen) == {f"CHUNK_DONE {step}", "RUN_FINISHED"} and seen[-1] == "RUN_FINISHED"
            and code in (None, 0))
    recovered = folder / "reconciled.json"
    if recovered.exists():
        record = read(recovered)
        done = done or (record["step"] == step and pinned(record["checkpoint"]).is_file() and "RUN_CRASHED" not in seen)
    crash = "RUN_CRASHED" in seen and seen[-1] == "RUN_CRASHED" and (run / "crash.txt").is_file()
    require(done or crash, f"Uncertain trainer exit, reconcile the attempt before retrying: {folder}")
    cmd = [sys.executable, "tools/health_check.py", "--run-id", physical]
    if not g.get("fixture") and not probe:
        cmd += ["--card", str(pinned(g["card"]))]
    if done and not probe:
        prior = [e["chunk"] for e in s["history"] if e.get("chunk") and e["status"] == "ok"]
        lineage = folder / "previous.json"
        write_json(lineage, prior)
        cmd += ["--previous-chunks", str(lineage)]
    before_eval = folder / "training-health.json"
    if not before_eval.exists():
        if trace_commit:
            cmd = instrument(ROOT, cmd, folder / "health-sources.json")
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        write_json(before_eval, read(run / "health.json"))
    observed = read(before_eval)
    report = None
    evaluator = g.get("evaluate")
    if (done and evaluator and not probe and observed["status"] in {"ok", "goal"} and
            (step == g[s["stage"]] or evaluator.get("when") == "each_chunk")):
        cp = Path(read(run / "chunks" / f"{step}.json")["checkpoint"]).resolve(strict=True)
        report = evaluate(evaluator, folder / "eval", g, dict(s, step=step), g["seed"], cp)
    snap = folder / "health.json"
    if not snap.exists():
        if report:
            subprocess.run([*cmd, "--report", str(report)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            observed = read(run / "health.json")
        write_json(snap, observed)
    health = read(snap)
    require(health["run_id"] == physical and health["status"] in FIRST and
            ((done and health["step"] == step) or (crash and health["status"] in {"crash", "nan"})),
            "Health/terminal mismatch")
    if crash:
        publish(folder / "crash.txt", (run / "crash.txt").read_text())
    return dict(physical=physical, chunk=read(run / "chunks" / f"{step}.json") if done else None,
                step=step if done else s["step"], markers=seen, reconciliation=pin(recovered) if recovered.exists() else None,
                health=pin(snap),
                log=pin(folder / "train.log"), status=health["status"],
                crash=pin(folder / "crash.txt") if crash else None, report=pin(report) if report else None,
                checkpoint=pin(Path(health["checkpoint"])) if health.get("checkpoint") else None)


def request(s, role, kind, evidence):
    s["ticket"] += 1
    step = evidence.get("step", s["step"]) if isinstance(evidence, dict) else s["step"]
    task = dict(id=f"{s['run']}-{s['ticket']:03d}-{kind}-{role}", owner=role, kind=kind, run=s["run"],
                step=step, evidence=evidence, recovery=s["good"], previous=s["tasks"][-1]["id"] if s["tasks"] else None)
    s["tasks"].append(task)
    s["phase"] = "WAIT"


def hold(s, why):
    s.update(phase="NEEDS_APPROVAL", reason=why)


def advance(s):
    s.update(phase="TRAIN", n=s["n"] + 1)


def route(s, g, ev):
    status = ev["status"]
    if status not in {"nan", "unstable"}:
        s["bad"] = 0
    if status != "crash":
        s["crashes"] = 0
    s["history"].append(ev)
    if status == "crash":
        s["crashes"] += 1
        s["bad"] = 0
        request(s, "reviewer" if s["crashes"] > 1 else "worker",
                "diagnose" if s["crashes"] > 1 else "repair", ev)
    elif status in {"nan", "unstable"}:
        s["bad"] += 1
        if s["bad"] >= 2:
            request(s, "reviewer", "diagnose", ev)
        elif s["good"]:
            request(s, "worker", "halve", ev)
        else:
            hold(s, "No verified normal checkpoint for rollback")
    elif status == "plateau":
        request(s, "reviewer", "diagnose", ev)
    elif status == "kill":
        request(s, "reviewer", "close", ev)
    else:
        completed_step(s, g, ev)


def completed_step(s, g, ev):
    s.update(step=ev["step"], good=ev["checkpoint"], physical=ev["physical"], bad=0, crashes=0, override=False, fork=False)
    if ev["status"] == "goal":
        s["phase"] = "CONFIRM"
    elif s["stage"] == "screen" and s["step"] >= g["screen"]:
        if g.get("fixture"):
            s["phase"] = "DONE"
        elif not ev["report"]:
            hold(s, "No approved screen comparison")
        elif not read(pinned(ev["report"]))["passed"]:
            request(s, "reviewer", "close", ev)
        elif g["full"] > s["step"]:
            s["stage"] = "full"
            advance(s)
        else:
            request(s, "reviewer", "close", ev)
    elif s["step"] >= g[s["stage"]]:
        request(s, "reviewer", "close", ev)
    else:
        advance(s)


def budget_base():
    path = ROOT / "state/research-budget.json"
    if path.exists():
        base = read(path)
    else:
        # Verified migration snapshot. Scribe can supply updated external counts in state/.
        base = {"total_gates": 1, "idea_gates": {"I1-tension": 1}, "claude_calls": {"2026-11-23": 1}}
    values = [base["total_gates"], *base["idea_gates"].values(), *base["claude_calls"].values()]
    require(all(type(x) is int and x >= 0 for x in values), "Invalid external budget counts")
    return base


def reserve(g, task, kind):
    """Charge a durable logical event once, across all runs in the checkout."""
    if g.get("fixture"):
        return True
    path = WORK / "budget.json"
    day = today()
    with FileLock(str(path) + ".lock"):
        b = read(path) if path.exists() else {"gates": {}, "calls": {}}
        # The conductor provides the already-spent counts at migration, separately from this ledger.
        base = budget_base()
        if kind == "gate":
            logical_id = task.get("logical_id", task["id"])
            if logical_id in b["gates"]:
                return True
            counts = b["gates"].values()
            bug = task["evidence"]["status"] == "crash"
            if (base["total_gates"] + len(counts) >= 20 or
                    (not bug and base["idea_gates"].get(g["idea"], 0) + list(counts).count(g["idea"]) >= 6)):
                return False
            b["gates"][logical_id] = None if bug else g["idea"]
        else:
            calls = b["calls"].setdefault(day, [])
            if task["id"] in calls:
                return True
            external = base["claude_calls"].get(day, 0)
            workspace = ROOT / "state/loop.json"
            if workspace.exists():
                current = read(workspace)
                # The conductor owns this external counter. Legacy state has no date.
                dated = current.get("claude_calls_date") or datetime.fromtimestamp(
                    workspace.stat().st_mtime, ZoneInfo("Asia/Seoul")).date().isoformat()
                if dated == day:
                    external = max(external, current.get("claude_calls_today", 0))
            if external + len(calls) >= 15:
                queue = ROOT / "state/review_queue.md"
                lines = queue.read_text().splitlines() if queue.exists() else []
                row = f"- {task['id']} {WORK / g['run'] / 'tasks' / task['id']} ({day})"
                if row not in lines:
                    publish(queue, "\n".join([*lines, row]) + "\n")
                return False
            calls.append(task["id"])
            queue = ROOT / "state/review_queue.md"
            if queue.exists():
                lines = queue.read_text().splitlines()
                left = [line for line in lines if not line.startswith(f"- {task['id']} ")]
                if left != lines:
                    publish(queue, "\n".join(left) + ("\n" if left else ""))
        write_json(path, b)
        return True


INSTRUCTIONS = {
    **research_queue.INSTRUCTIONS,
    "check": "대조한 health의 status를 첫 줄에 그대로 매핑(ok/goal=OK, 그 외 ANOMALY <status>). "
             "facts 필드에 수치·추세·파일 근거를 요약. 실제 연구는 해당 task-id로 STATUS/journal에 한 번 기록.",
    "reconcile": "중단된 train/eval 로그, 종료 마커, 체크포인트를 대조. 중복 작업 금지. "
                 "기존 증거 복원은 action=recheck, 마커·새 청크 없는 중단은 retry_empty, 출판 직후 마커 유실은 verify_published와 fix, 불확실하면 NEEDS_APPROVAL.",
    "repair": "crash.txt와 로그로 원인을 재현·조사. 승인된 버그 범위만 수정. cause와 fix에 원인과 수정 증거(별도 commit 또는 "
              "호출 오류 교정)를 작성. 스모크 학습은 train이 수행한다. 이미 쓰인 결과가 무효이면 invalid_runs에 기록.",
    "halve": "마지막 정상점의 optimizer lr과 SHA를 확인. 이 점의 절반으로 재개하는 승인된 복구만 확인. fix에 근거.",
    "verify": "worker 변경과 train의 격리 수정 스모크 원자료를 독립 대조. verified=true와 facts에 증거. "
              "worker의 invalid_runs 항목은 journal에 표시.",
    "diagnose": "지정된 scribe 요약과 lessons만 읽어 action=continue|resume|stop|revise_env 및 reason을 반환. "
                "resume에서 허용된 변경은 changes=half_lr뿐이다. 카드 밖 변경은 NEEDS_APPROVAL.",
    "close": "지정된 scribe 요약·카드·lessons만 읽어 action=stop, hypothesis, reason, lesson을 반환. "
             "대조 증거가 있으면 finding=supported|refuted|discuss, question을 추가. 일상 종료는 finding 생략.",
    "confirm": "세 seed의 run·step·대조 수치와 재현 파일을 검증. 모두 카드 기준 통과 시 facts, question, verified=true. "
               "실패가 있으면 verified=false와 facts.",
    "eval_facts": "등록된 카드·seed별 비교와 원자료를 대조해 facts, verified=true를 반환하라. 수치·추세만 보고한다.",
    "eval_judge": "scribe 요약과 지정 카드로 평가 완료 판정. action=stop|goal|revise_env, reason을 명시. "
                  "stop이면 hypothesis/lesson 포함. goal은 seed 3개가 각각 카드 기준을 충족한 근거를 seed_results에 "
                  "문자열 seed키, {passed:true,reason:카드 근거,source:해당 seed의 비교 핀} 값으로 작성하고 question을 지정한다. 카드 변경은 question 필수.",
    "goal_gates": "세 seed의 goal은 이미 독립 확인했다. 과학 카드와 scribe 요약으로 후속 후보의 각 기준을 "
                  "별도 판정하여 gates와 reason을 반환한다. 기준 미충족은 passed=false로 기록한다.",
    "record": "evidence의 result JSON을 읽고 report 경로에 실제 결과·수치·근거를 기록. report 안에 result와 sources의 경로를 넣어라. "
              "decision이 있으면 report에 decision 경로도 넣고, outcome·measurements를 그대로 적어라. 각 ledgers 파일에 record_id, outcome, report 경로를 포함한 한 줄을 추가·갱신한다. decision의 lesson은 lessons에 기록. "
              "facts에 결과를 요약하고 next에는 승인 후보/대기 근거를 쓰라. 인계와 실행 권한 대조는 서비스가 수행한다.",
}


def task_path(d, t):
    return d / "tasks" / t["id"]


def submit(folder, result, data, token=None):
    task = read(folder / "task.json")
    if not token or not secrets.compare_digest(sha_token(token), read(folder / "receipt-key.json")["hash"]):
        pane(task["owner"])
    require(isinstance(data, dict), "Receipt data must be an object")
    require(result in {"RESULT: OK", "RESULT: FAIL", "RESULT: NEEDS_APPROVAL", *FIRST.values()}, "Invalid RESULT")
    d = folder.parent.parent
    with FileLock(d / "state.lock"):
        report = {"result": result, "data": data, "owner": task["owner"], "task": task["id"]}
        path = folder / "reply.json"
        require(not path.exists() or read(path) == report, "Conflicting reply for completed task")
        if not path.exists():
            if (d / "state.json").exists():
                active = read(d / "state.json")
                require(active["phase"] == "WAIT" and active["tasks"][-1]["id"] == task["id"], "Superseded task")
                if task["kind"] == "queue_issue_grant" and result == "RESULT: OK":
                    research_queue.check_issued_grant(ROOT, active, task, data)
            write_json(path, report)
        # reply.json is authoritative; the inbox also follows the conductor's existing contract.
        destination = ROOT / "inbox" / (task["id"] + ".md")
        fields = ("facts", "action", "reason", "cause", "fix", "next", "question")
        summary = [" ".join(str(data[k]).split())[:360] for k in fields if data.get(k)]
        publish(destination, "\n".join([result, *summary, str(path.relative_to(ROOT)), ""]))


def sha_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def task_brief(g, s, t):
    owner, kind = t["owner"], t["kind"]
    facts = t["evidence"]
    # The scientific reviewer gets only the scribe summary and explicitly named material.
    if owner == "reviewer" and not kind.startswith("queue_"):
        checks = [x for x in s["tasks"] if x["owner"] == "scribe" and x.get("reply", {}).get("data", {}).get("facts")]
        facts = {"summary": checks[-1]["reply"]["data"]["facts"] if checks else "", "card": g.get("card"),
                 "lessons": "lessons.md", "step": s["step"]}
        if kind == "eval_judge":
            facts["comparisons"] = t["evidence"]["comparisons"]
            facts["seeds"] = t["evidence"]["seeds"]
    brief = {**t, "evidence": facts, "instruction": INSTRUCTIONS[kind]}
    if not g.get("fixture") and kind in {"check", "eval_facts", "confirm", "eval_judge", "close", "goal_gates"}:
        gates = t.get("gate_ids") or research_queue.requested_gates(ROOT, WORK, g)
        if gates:
            brief["gate_ids"] = gates
            brief["scientific_card"] = research_queue.scientific_card(g)
            if owner == "scribe":
                brief["instruction"] += " gate_ids별로 지정 카드의 비교값·재현 자료 경로를 facts에 남긴다."
            else:
                brief["gate_sources"] = gate_sources(t["evidence"], s.get("confirmations", []))
                brief["instruction"] += (
                    " gate_ids 각각을 scientific_card 원문으로 판정한다. gates는 ID별 "
                    "{passed:bool,reason:카드 조항과 실측 대조값,sources:[gate_sources의 해당 원자료 핀]}이다.")
                if kind != "goal_gates":
                    brief["instruction"] += (" 정상 SCREEN에서 후속 카드 기준이 모두 충족되면 action=advance와 "
                                            "hypothesis/reason/lesson을 쓸 수 있다. 실패·중단·자료 누락은 통과 처리하지 않는다.")
    if owner == "reviewer":
        brief.pop("recovery", None)
    return brief


def dispatch(d, g, s, transport):
    t = s["tasks"][-1]
    folder = task_path(d, t)
    folder.mkdir(parents=True, exist_ok=True)
    owner, kind = t["owner"], t["kind"]
    if g.get("fixture") and owner == "reviewer":
        hold(s, "Unexpected scientific review in isolated B2 smoke")
        return True
    assignment = folder / "task.json"
    if not assignment.exists():
        write_json(assignment, task_brief(g, s, t))
    brief = read(assignment)
    reply = folder / "reply.json"
    if reply.exists():
        r = read(reply)
        require((r["owner"], r["task"]) == (owner, t["id"]), "Reply identity mismatch")
        t["reply"] = r
        next_state = copy.deepcopy(s)
        try:
            consume(d, g, next_state, t, r["result"], r["data"])
            s.update(next_state)
        except (ValueError, TypeError, KeyError, OSError) as error:
            t["invalid_reply"] = str(error)
            if kind == "queue_issue_grant" or t.get("retry_count", 0) >= 2:
                hold(s, f"Unresolved {kind} receipt: {error}")
            else:
                request(s, owner, kind, t["evidence"])
                s["tasks"][-1].update(retry_count=t.get("retry_count", 0) + 1, correction=str(error),
                                      logical_id=t.get("logical_id", t["id"]))
                if brief.get("gate_ids"):
                    s["tasks"][-1]["gate_ids"] = brief["gate_ids"]

        return True
    if (folder / "sent.json").exists():
        return False
    # A scoped receipt also works in Codex tool shells which do not inherit HERDR_ENV.
    token = secrets.token_hex(16)
    sharpen = ""
    if kind in {"repair", "diagnose"}:
        sharpen = (f"Apply {PLUGIN}/skills/sharpen/SKILL.md to this exact incident. "
                   "Use the assigned evidence and independent test; preserve the approved scope. ")
    scoped_dir = shlex.quote(str(ROOT))
    reply_command = shlex.join([sys.executable, str(Path(__file__).resolve()), "reply", str(folder)])
    prompt = (f"Read {MODE}/worker.md before anything else.\n"
              f"Goal: {brief['instruction']}\nRead {MODE}/SKILL.md, {MODE}/playbooks/autopilot-full.md and {folder}/task.json. "
              f"{sharpen}Owner={owner}, task={t['id']}. 상위 권한은 기존 카드·지휘 승인으로 한정. "
              "eval/·과학 기준 변경, 임의 코드 실행 승인, 외부 PR·merge 금지. "
              + ("격리 B2 고장 주입이다. b2-invalid 인자 제거가 교정이다. 코드·연구 기록 수정을 하지 마라. " if g.get("fixture") else "") +
              f"Resolve relative evidence in {scoped_dir}. Use this checkout as cwd and PYTHONPATH for local checks. "
              f"Write back from your pane using cd {scoped_dir} && PYTHONPATH={scoped_dir} {reply_command} "
              f"--token {token} --result 'RESULT: OK' --data '{{...}}' (set actual RESULT and required fields). "
              "이 명령이 inbox 첫 줄과 상세 경로를 쓴다. 완료 후 멈춰라.")
    if owner == "reviewer" and transport == "mailbox":
        publish(folder / "delivery.md", "지휘자는 reviewer에게 /clear를 보낸 직후 prompt.md를 전달한다.\n")
    if transport != "mailbox":
        require(state()["panes"][owner] == ROLES[owner], "Pane mapping changed")
        if not transport_ready(owner):
            return False
    if owner == "reviewer" and not reserve(g, t, "claude"):
        return False
    write_json(folder / "receipt-key.json", {"hash": sha_token(token)})
    publish(folder / "prompt.md", prompt)
    if transport == "mailbox":
        write_json(folder / "sent.json", {"owner": owner, "transport": "mailbox"})
        return False
    # Write before delivery: a timeout/agent crash cannot cause a second prompt.
    write_json(folder / "sent.json", {"owner": owner, "time": time.time()})
    try:
        if owner == "reviewer":
            subprocess.run(["herdr", "agent", "prompt", ROLES[owner], "/clear"], check=True)
            subprocess.run(["herdr", "agent", "wait", ROLES[owner], "--timeout", "30000"], check=True)
            require(transport_ready(owner), "Reviewer did not settle after /clear")
        ack = subprocess.run(["herdr", "agent", "prompt", ROLES[owner], prompt], check=True, capture_output=True, text=True)
        if ack.stdout:
            target = json.loads(ack.stdout)["result"]["agent"]
            require(target.get("pane_id") == ROLES[owner], "Unexpected Herdr destination")
            write_json(folder / "delivery.json", {"task": t["id"], "channel": "herdr", "pane": target["pane_id"]})
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        publish(folder / "delivery-error.txt", str(error))
        print(f"LOOP_DELIVERY_UNCERTAIN {folder}", flush=True)
    return False


def transport_ready(owner):
    result = subprocess.run(["herdr", "agent", "get", ROLES[owner]], capture_output=True, text=True)
    if result.returncode:
        return False
    entry = json.loads(result.stdout)["result"]
    agent = entry.get("agent", entry)
    return agent.get("pane_id") == ROLES[owner] and agent.get("agent_status") in {"idle", "done"} and agent.get("agent") in (
        {"codex", "claude", "claude-code"} if owner == "conductor" else
        {"claude", "claude-code"} if owner == "reviewer" else {"codex"})


def checkpoint_lr(ref):
    import torch

    cp = torch.load(pinned(ref), map_location="cpu", weights_only=True)
    rates = {group["lr"] for group in cp["optimizer_state_dict"]["param_groups"]}
    require(len(rates) == 1, "Mixed optimizer learning rates; needs a card decision")
    lr = rates.pop()
    require(math.isfinite(lr) and lr > 0, "Invalid optimizer learning rate")
    return lr


def gate_sources(event, confirmations):
    """Only measured inputs from the current SCREEN/confirmation may support a card verdict."""
    refs = []
    for ref in [event.get("raw"), event.get("report"), *event.get("comparisons", []), *confirmations]:
        if ref and ref not in refs:
            refs.append(ref)
        if ref and ref != event.get("raw"):
            native = read(pinned(ref)).get("source")
            if native and native not in refs:
                pinned(native)
                refs.append(native)
    return refs


def card_verdict(d, g, s, t, data, action):
    """Persist only the assigned card's decisions against the run's actual measured inputs."""
    brief = read(task_path(d, t) / "task.json")
    wanted = brief.get("gate_ids", [])
    gates = data.get("gates")
    require(wanted and isinstance(gates, dict) and set(gates) == set(wanted),
            "Return one evidence-bound verdict for each assigned card gate")
    card = research_queue.scientific_card(g)
    require(brief["scientific_card"] == card and pinned(card) == ROOT / "ideas" / (g["idea"] + ".md"),
            "Missing approved scientific card revision")
    ev = s["history"][-1]
    allowed = gate_sources(ev, s["confirmations"])
    for key, row in gates.items():
        require(isinstance(row, dict) and set(row) == {"passed", "reason", "sources"} and
                type(row["passed"]) is bool and isinstance(row["reason"], str) and row["reason"].strip() and
                isinstance(row["sources"], list) and row["sources"] and all(ref in allowed for ref in row["sources"]),
                f"Missing measured evidence or card judgment for {key}")
        for ref in row["sources"]:
            pinned(ref)
        if g.get("evaluation", {}).get("format") == "i1_screen":
            require(ev["raw"] in row["sources"], "I1 card judgments must reference the native 63-cell result")
    if action == "advance":
        require(all(row["passed"] for row in gates.values()) and ev["status"] == "ok" and
                ((t["kind"] == "eval_judge" and ev.get("verdict") == "review") or
                 (t["kind"] == "close" and ev.get("report") and read(pinned(ev["report"])).get("passed") is True)),
                "A failed or incomplete SCREEN cannot advance")
    return {"gates": gates, "card": card}


def decision(s, data, action="stop", verdict=None):
    path = ROOT / "decisions" / (s["run"] + ".json")
    payload = dict(action=action, changes=[], hypothesis=data.get("hypothesis"), reason=data["reason"], lesson=data.get("lesson"),
                   run=s["run"], step=s["tasks"][-1]["step"], task=s["tasks"][-1].get("logical_id", s["tasks"][-1]["id"]))
    if verdict:
        payload.update(verdict)
    require(not path.exists() or read(path) == payload, f"Existing decision: {path}")
    if not path.exists():
        write_json(path, payload)
    return pin(path)


def alert(g, s, finding, question, reports):
    require(finding in {"supported", "refuted", "discuss", "goal"} and question.strip() and reports,
            "Scientific notification requires a finding, comparison and decision question")
    evidence = []
    for ref in reports:
        r = read(pinned(ref))
        require(r["run_id"] == g["run"] and r["seed"] in g["seeds"] and r["metric"] and
                all(type(r[key]) in (float, int) and math.isfinite(r[key]) for key in ("value", "control")),
                "Incomplete control/seed evidence")
        evidence.append(dict(run=r["run_id"], seed=r["seed"], step=r["step"], metric=r["metric"],
                             value=r["value"], control=r["control"], repro=ref))
    message = dict(run=g["run"], idea=g["idea"], finding=finding, evidence=evidence, question=question)
    # One durable inbox notification per approved run; stable across close/confirm/restart.
    path = ROOT / "inbox" / (g["run"] + "-result.json")
    # Preserve the first finding and append final replication to the same inbox item.
    first = read(path) if path.exists() else message
    result = dict(first)
    if finding == "goal" and first["finding"] != "goal":
        result["confirmed_goal"] = message
    if not path.exists() or result != first:
        write_json(path, result)
    notice = ROOT / "inbox" / (g["run"] + "-result.md")
    lines = ["RESULT: OK"]
    entries = [result, result["confirmed_goal"]] if "confirmed_goal" in result else [result]
    for entry in entries:
        numbers = ", ".join(f"s{x['seed']} {x['metric']} {x['value']} / control {x['control']}" for x in entry["evidence"])
        lines.extend([f"{g['run']} {entry['finding']}", " ".join(numbers.split()), " ".join(entry["question"].split())])
    contents = "\n".join([*lines, str(path), ""])
    if not notice.exists() or notice.read_text() != contents:
        publish(notice, contents)
    return pin(path)


def deliver_queue_notice(directory, run, key, body):
    return research_notify.deliver(directory, run, key, body, once, lambda: transport_ready("conductor"))


def wake(d, g, s, transport):
    if g.get("fixture"):
        return True
    # Scientific decisions reach the human UI even when agent work uses the mailbox.
    messages = []
    recording = s["phase"] == "WAIT" and s["tasks"] and s["tasks"][-1]["kind"] == "record"
    if s.get("notification") and not recording:
        result = read(pinned(s["notification"]))
        for entry in [result, *([result["confirmed_goal"]] if "confirmed_goal" in result else [])]:
            if entry["finding"] in {"goal", "refuted", "discuss"}:
                numbers = [f"s{x['seed']} {x['metric']} {x['value']} / control {x['control']}" for x in entry["evidence"]]
                body = f"{g['run']} {entry['finding']}\n" + "\n".join(numbers) + f"\n{entry['question']}\n{s['notification']['path']}"
                messages.append((entry["finding"], body))
    if s.get("card_change"):
        c = s["card_change"]
        messages.append(("card-change", f"{g['run']} step={c['step']} card change\n{c['reason']}\n{c['question']}\n{c['evidence']}"))
    accepted = [deliver_queue_notice(d, g["run"], name, body) for name, body in messages]
    return all(accepted)


def card_change(s, g, t, data):
    reason = data.get("reason")
    question = data.get("question") or f"카드 변경을 승인할까요? {reason}"
    require(isinstance(reason, str) and reason.strip(), "Card change needs a specific reason")
    task = task_path(WORK / g["run"], t) / "task.json"
    refs = [str(task.relative_to(ROOT))]
    if g.get("card"):
        refs.append(g["card"]["path"])
    if s["history"]:
        ev = s["history"][-1]
        refs.extend(r["path"] for key in ("raw", "health", "report") if (r := ev.get(key)))
        refs.extend(r["path"] for r in ev.get("comparisons", []))
    s["card_change"] = dict(reason=reason, question=question, step=t["step"], evidence=" ".join(refs))
    hold(s, reason)


def start_record(d, g, s, outcome, decision_ref=None):
    latest = s["history"][-1]
    sources = [ref for key in ("raw", "health", "report", "log") if (ref := latest.get(key))]
    sources.extend(ref for ref in latest.get("comparisons", []) if ref not in sources)
    sources.extend(ref for ref in s.get("confirmations", []) if ref not in sources)
    if not sources and latest.get("checkpoint"):
        sources.append(latest["checkpoint"])
    require(sources, "Cannot close without measured evidence")
    for ref in sources:
        pinned(ref)
    verdict = {}
    if decision_ref:
        record = read(pinned(decision_ref))
        require(record["run"] == g["run"] and record["step"] == latest["step"], "Decision does not match final evidence")
        if "gates" in record:
            verdict = {"card": record["card"], "gates": record["gates"]}
            for row in record["gates"].values():
                sources.extend(ref for ref in row["sources"] if ref not in sources)
    measurements = [f"{g['run']} step={latest['step']} status={latest['status']}"]
    for ref in sources:
        if ref not in [latest.get("report"), *latest.get("comparisons", []), *s.get("confirmations", [])]:
            continue
        row = read(pinned(ref))
        if {"seed", "metric", "value", "control"} <= set(row):
            measurements.append(f"s{row['seed']} {row['metric']}={row['value']} control={row['control']}")
    evidence = dict(run=g["run"], idea=g["idea"], step=latest["step"], outcome=outcome, measurements=measurements,
                    sources=sources, decision=decision_ref, notification=s.get("notification"), **verdict)
    path = d / "result.json"
    require(not path.exists() or read(path) == evidence, "Conflicting run result")
    if not path.exists():
        write_json(path, evidence)
    ledgers = ["journal.md", "STATUS.md"]
    if decision_ref and read(pinned(decision_ref)).get("lesson"):
        ledgers.append("lessons.md")
    if (ROOT / "ideas/backlog.md").is_file():
        ledgers.append("ideas/backlog.md")
    request(s, "scribe", "record", dict(result=pin(path), sources=sources, decision=decision_ref,
                                        report=f"runs/{g['run']}/report.md", ledgers=ledgers, outcome=outcome))
    last = s["tasks"][-1]
    last["evidence"]["record_id"] = last["id"]


def verify_records(g, spec, data):
    result = read(pinned(spec["result"]))
    require(result["run"] == g["run"] and data.get("facts"), "Missing scribe result summary")
    report = (ROOT / spec["report"]).resolve(strict=True)
    require(report.is_relative_to(ROOT / "runs" / g["run"]), "Result report outside run")
    body = report.read_text()
    for ref in [spec["result"], *spec["sources"], *([spec["decision"]] if spec.get("decision") else [])]:
        pinned(ref)
        require(ref["path"] in body, f"Result report missing evidence {ref['path']}")
    require(spec["outcome"] in body and all(line in body for line in result["measurements"]),
            "Report missing measured outcome or seed/control comparison")
    records = {"result": spec["result"], "report": pin(report), "ledgers": {}}
    for name in spec["ledgers"]:
        path = ROOT / name
        matched = [line for line in path.read_text().splitlines() if spec["record_id"] in line and
                   spec["outcome"] in line and spec["report"] in line]
        require(len(matched) == 1, f"{name} requires one linked entry for {spec['record_id']}")
        if name == "lessons.md":
            lesson = read(pinned(spec["decision"]))["lesson"]
            lessons = lesson if isinstance(lesson, list) else [lesson]
            for item in lessons:
                text = item.get("lesson") if isinstance(item, dict) else item
                require(isinstance(text, str) and text in matched[0], "Lesson disagrees with the close decision")
        records["ledgers"][name] = {"file": pin(path), "entry": matched[0]}
    return records


def reconcile_launch(d, s, phase, action, evidence):
    require(phase in {"TRAIN", "PROBE"}, "Only an interrupted training launch can be replaced")
    folder = jobdir(d, s) / ("smoke" if phase == "PROBE" else "chunk")
    plan = read(folder / "launch.json")
    run = ROOT / "runs" / plan["physical"]
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "verify_published":
            import torch

            step = s["step"] + plan["count"]
            chunk = read(run / "chunks" / f"{step}.json")
            cp = Path(chunk["checkpoint"]).resolve(strict=True)
            require(cp.is_relative_to(run.resolve()) and chunk["start"] == s["step"] and chunk["step"] == step
                    and not (run / "crash.txt").exists() and "RUN_CRASHED" not in markers(folder / "train.log"),
                    "Unverified checkpoint publication")
            native = torch.load(cp, weights_only=True, map_location="cpu")
            require(native["infos"]["legged_gym"]["next_iteration"] == step, "Checkpoint iteration mismatch")
            write_json(folder / "reconciled.json", dict(step=step, checkpoint=pin(cp), worker_evidence=evidence))
            s["phase"] = phase
            return
        require(not any(int(p.stem) > s["step"] for p in (run / "chunks").glob("[0-9]*.json")) and
                not markers(folder / "train.log"), "Published output requires direct reconciliation")
        s.update(n=s["n"] + 1, phase=phase, fork=True)


def close_result(d, g, s, ev, data):
    action = data["action"]
    require(action in {"stop", "advance"} and "lesson" in data and all(data.get(k) for k in ("reason", "hypothesis")),
            "L7 requires a complete card decision")
    verdict = card_verdict(d, g, s, s["tasks"][-1], data, action) if action == "advance" else None
    if data.get("finding") in {"refuted", "discuss"}:
        s["notification"] = alert(g, s, data["finding"], data["question"], ev.get("comparisons") or ([ev["report"]] if ev.get("report") else []))
    start_record(d, g, s, "CLOSED", decision(s, data, action, verdict))


def consume(d, g, s, t, result, data):
    kind, ev = t["kind"], t["evidence"]
    if kind.startswith("queue_"):
        research_queue.consume(ROOT, s, t, data, result, validate_grant)
    elif kind == "eval_facts" and result == "RESULT: OK":
        require(data.get("verified") is True and data.get("facts"), "Missing verified evaluation summary")
        if not reserve(g, t, "gate"):
            hold(s, "GATE limit reached (6 per idea / 20 overall)")
            return
        s["history"].append(ev)
        if ev["verdict"] == "goal" and len(ev["seeds"]) == 3:
            s["confirmations"] = ev["comparisons"]
            request(s, "scribe", "confirm", ev["comparisons"])
        else:
            request(s, "reviewer", "eval_judge" if ev["verdict"] == "review" else "close", ev)
    elif kind == "eval_judge" and result == "RESULT: OK":
        require(data.get("reason"), "Reviewer verdict lacks card evidence")
        if data["action"] == "goal":
            seeds = data.get("seed_results", {})
            require(len(ev["seeds"]) == 3 and set(seeds) == {str(i) for i in ev["seeds"]},
                    "Missing three scientific seed verdicts")
            for seed, ref in zip(ev["seeds"], ev["comparisons"], strict=True):
                row = seeds[str(seed)]
                require(isinstance(row, dict) and row.get("passed") is True and row.get("source") == ref and
                        isinstance(row.get("reason"), str) and row["reason"].strip() and read(pinned(ref))["seed"] == seed,
                        "Goal requires positive, evidence-bound scientific verdicts for every seed")
            s["confirmations"] = ev["comparisons"]
            named = read(task_path(d, t) / "task.json").get("gate_ids")
            verdict = card_verdict(d, g, s, t, data, "goal") if named or data.get("gates") else None
            ref = decision(s, data, "goal", verdict) if verdict else None
            s["notification"] = alert(g, s, "goal", data["question"], ev["comparisons"])
            start_record(d, g, s, "REPORTED", ref)
        elif data["action"] == "revise_env":
            card_change(s, g, t, data)
        else:
            close_result(d, g, s, ev, data)
    elif result == "RESULT: NEEDS_APPROVAL" and data.get("action") == "revise_env":
        card_change(s, g, t, data)
    elif result == "RESULT: NEEDS_APPROVAL":
        hold(s, data.get("reason", "Owner requests approval"))
    elif kind == "check":
        require(result == FIRST[ev["status"]] and data.get("facts"), "Scribe RESULT disagrees with health")
        if reserve(g, t, "gate"):
            report = read(pinned(ev["report"])) if ev.get("report") else {}
            if ev["status"] != "goal" and report.get("finding") in {"discuss", "refuted"} and not g.get("fixture"):
                s["notification"] = alert(g, s, report["finding"], report["question"], [ev["report"]])
            route(s, g, ev)
        else:
            hold(s, "GATE limit reached (6 per idea / 20 overall)")
    elif result != "RESULT: OK":
        if kind in {"repair", "verify"}:
            s["crashes"] += 1
            request(s, "reviewer", "diagnose", ev)
        else:
            hold(s, data.get("reason", "Unresolved " + kind))
    elif kind == "reconcile":
        require(data.get("fix"), "Uncertain attempt needs evidence")
        if data.get("action") in {"retry_empty", "verify_published"}:
            reconcile_launch(d, s, ev["phase"], data["action"], data["fix"])
        else:
            require(data.get("action") == "recheck", "Uncertain attempt needs reconciliation")
            s["phase"] = ev["phase"]
    elif kind == "repair":
        require(data.get("cause") and data.get("fix"), "Need cause and correction evidence")
        s["phase"] = "PROBE"
        s["repair"] = t["id"]
    elif kind == "verify":
        require(data.get("verified") is True and data.get("facts"), "Independent smoke evidence required")
        advance(s)
    elif kind == "halve":
        require(data.get("fix"), "Worker rollback receipt required")
        s.update(lr=checkpoint_lr(s["good"]) / 2, override=True)
        advance(s)
    elif kind == "diagnose":
        action = data["action"]
        require(data.get("reason"), "Reviewer reason required")
        if action == "stop":
            request(s, "reviewer", "close", ev)
        elif action == "continue" and not data.get("changes"):
            if ev.get("status") == "plateau":
                completed_step(s, g, ev)
            elif ev.get("status") == "crash" or s["crashes"]:
                request(s, "worker", "repair", ev)
            else:
                advance(s)
        elif action == "resume" and data.get("changes") == "half_lr" and s["good"]:
            request(s, "worker", "halve", ev)
        elif action == "revise_env":
            card_change(s, g, t, data)
        else:
            hold(s, "Approval required for " + str(action))
    elif kind == "close":
        close_result(d, g, s, ev, data)
    elif kind == "goal_gates":
        require(data.get("reason"), "Describe the card decision")
        verdict = card_verdict(d, g, s, t, data, "goal")
        start_record(d, g, s, "REPORTED", decision(s, data, "goal", verdict))
    elif kind == "record":
        require(data.get("next"), "Missing next approved candidate or reason none is available")
        s.update(phase=ev["outcome"], records=verify_records(g, ev, data), next_candidate=data["next"])
    elif kind == "confirm":
        require(data.get("facts"), "Independent seed evidence required")
        seeds = [read(pinned(r)) for r in s["confirmations"]]
        require(len(seeds) == 3 and [r["seed"] for r in seeds] == g["seeds"] and
                len(set(g["seeds"])) == 3, "Missing distinct confirmed seeds")
        if data.get("verified") is True and all(r["passed"] is True for r in seeds):
            s["notification"] = alert(g, s, "goal", data["question"], s["confirmations"])
            named = read(task_path(d, t) / "task.json").get("gate_ids")
            if named:
                request(s, "reviewer", "goal_gates", s["history"][-1])
                s["tasks"][-1]["gate_ids"] = named
            else:
                start_record(d, g, s, "REPORTED")
        else:
            request(s, "reviewer", "close", s["history"][-1])


def tick(d, g, s, transport):
    phase = s["phase"]
    if phase == "WAIT":
        return dispatch(d, g, s, transport)
    if phase == "EVALUATE":
        ev = research_eval.execute(ROOT, d, g, once)
        request(s, "scribe", "eval_facts", ev)
    elif phase == "TRAIN":
        ev = analyze(d, g, s)
        request(s, "scribe", "check", ev)
    elif phase == "PROBE":
        ev = analyze(d, g, s, probe=True)
        if ev["status"] != "ok":
            s["crashes"] += 1
            request(s, "reviewer", "diagnose", ev)
        else:
            request(s, "scribe", "verify", {"smoke": ev, "worker": s["tasks"][-1]["reply"]})
    elif phase == "CONFIRM":
        if not g.get("confirm"):
            hold(s, "Seed confirmation protocol was not approved")
        elif len(s["confirmations"]) < 3:
            seed = g["seeds"][len(s["confirmations"])]
            path = evaluate(g["confirm"], d / f"confirm-{seed}", g, s, seed, pinned(s["good"]))
            s["confirmations"].append(pin(path))
        else:
            request(s, "scribe", "confirm", s["confirmations"])
    return True


def service(d, g, transport, smoke):
    plugin_ready()
    manifest = d / "implementation.json"
    if not manifest.exists() or g.get("auto_worker"):
        paths = [ROOT / name for name in ("tools/research_loop.py", "tools/research_eval.py", "tools/research_notify.py",
                                          "tools/research_queue.py", "tools/health_check.py", "tools/smoke_b2.sh", "train.py",
                                          "legged_gym/scripts/train.py", "legged_gym/utils/task_registry.py")]
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        receipt = dict(commit=head, pstack=REV, sources=[pin(p) for p in paths])
        if g.get("auto_worker"):
            require(head == g["revision"], "Automatic smoke requires the requested revision")
            shipped = [str(p.relative_to(ROOT)) for p in paths if p.parent == ROOT / "tools"]
            require(subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *shipped], cwd=ROOT).returncode == 0,
                    "Automatic smoke must run the committed implementation")
            require(not manifest.exists() or read(manifest) == receipt, "Smoke source changed during restart")
        if not manifest.exists():
            write_json(manifest, receipt)
    require(d.name == g["run"] and bool(g.get("fixture")) == smoke, "Grant namespace mismatch")
    while True:
        with FileLock(d / "state.lock"):
            path = d / "state.json"
            s = read(path) if path.exists() else initial(g)
            if s.get("notification") and s["phase"] not in TERMINAL:
                wake(d, g, s, transport)
            if s["phase"] in {"CLOSED", "REPORTED"} and not s.get("records"):
                decision_path = ROOT / "decisions" / (g["run"] + ".json")
                start_record(d, g, s, s["phase"], pin(decision_path) if decision_path.exists() else None)
                write_json(path, s)
            if s["phase"] in TERMINAL:
                print(f"LOOP_{s['phase']} {d} {s.get('reason', '')}", flush=True)
                if s["phase"] == "CLOSED":
                    closure = ROOT / "inbox" / (g["run"] + "-closed.md")
                    if not closure.exists():
                        next_candidate = " ".join(str(s["next_candidate"]).split())
                        publish(closure, f"RESULT: OK\n{g['run']} CLOSED\n{next_candidate}\n{path}\n")
                if s["phase"] == "NEEDS_APPROVAL":
                    notice = ROOT / "inbox" / (g["run"] + "-approval.md")
                    if not notice.exists():
                        publish(notice, f"RESULT: NEEDS_APPROVAL\n{s['reason']}\n{path}\n")
                if wake(d, g, s, transport):
                    return s["phase"]
                return "WAIT_DELIVERY"
            try:
                if not smoke:
                    current = state()
                    auth = ROOT / "state/approved-runs" / (g["run"] + ".json")
                    recording_closed_run = (current.get("phase") in {"CLOSED", "REPORTED"} and
                                            s["phase"] == "WAIT" and s["tasks"][-1]["kind"] == "record")
                    if (current.get("mode", "LOOP") != "LOOP" or current.get("run_id") != g["run"]
                            or (current.get("phase") not in ACTIVE and not recording_closed_run)
                            or not auth.exists() or read(auth) != g):
                        return "SUSPENDED"
                    if s["phase"] != "WAIT":
                        approved(effective_grant(g, s))
                        budget_base()
                changed = tick(d, g, s, transport)
            except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
                changed = True
                if isinstance(error, ApprovalError):
                    # A legitimate source repair can be authorized while the train pane is waiting.
                    if s.get("repair") and s["phase"] == "PROBE":
                        if s.get("awaiting_repair") != str(error):
                            s["awaiting_repair"] = str(error)
                            write_json(path, s)
                            name = s["repair"] + "-approval"
                            notice = ROOT / "inbox" / f"{g['run']}-{name}.md"
                            publish(notice, f"RESULT: NEEDS_APPROVAL\n{error}\nstate/approved-repairs/{s['repair']}.json\n")
                            print(f"LOOP_WAIT_REPAIR {s['repair']} {error}", flush=True)
                        changed = False
                    else:
                        hold(s, str(error))
                elif s["phase"] in {"TRAIN", "PROBE", "CONFIRM"}:
                    request(s, "worker", "reconcile", {"phase": s["phase"], "error": str(error),
                                                      "artifacts": str(jobdir(d, s))})
                else:
                    hold(s, str(error))
            if changed or not path.exists():
                write_json(path, s)
                print(f"LOOP_{s['phase']} {s['run']} step={s['step']} attempt={s['n']}", flush=True)
        if not changed:
            time.sleep(2)


def smoke_dir(request_id=None, revision=None):
    pointer = WORK / "smoke-active.json"
    if request_id is not None:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,48}", request_id), "Invalid B2 request ID")
        require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{7,40}", revision), "Supply the expected commit")
        run = "b2-loop-" + request_id
        d = WORK / run
        if (d / "grant.json").exists():
            grant = read(d / "grant.json")
            require(grant.get("request_id") == request_id and grant.get("revision", "").startswith(revision),
                    "Smoke ID belongs to a different request")
            return d
        require(not d.exists() and not (ROOT / "runs" / run).exists(), "Smoke ID already exists")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        require(head.startswith(revision), "Training checkout is at a different commit")
        require(transport_ready("worker"), "Start this fresh smoke when the Codex worker is idle")
    elif pointer.exists():
        d = WORK / read(pointer)["run"]
        path = d / "state.json"
        if not path.exists() or read(path)["phase"] not in TERMINAL:
            return d
    if request_id is None:
        run = "b2-loop-" + uuid.uuid4().hex[:12]
    d = WORK / run
    grant = dict(fixture=True, request_id=request_id, revision=head if request_id else None, auto_worker=bool(request_id),
                 run=run, idea="B2-smoke", seed=40, seeds=[40, 41, 42],
                 task="mini_cheetah_allgaits", chunk=1, screen=2, full=2, lr=0.001,
                 options=dict(rl_device="cpu", num_envs=4, num_threads=1, torch_threads=1))
    with TemporaryDirectory(dir=WORK, prefix=".new-smoke-") as temp:
        prepared = Path(temp) / "run"
        prepared.mkdir()
        write_json(prepared / "grant.json", grant)
        prepared.rename(d)
    write_json(pointer, {"run": run})
    return d


def active_dir():
    current = state()
    run = current.get("run_id")
    if current.get("mode", "LOOP") != "LOOP" or not run:
        return None
    require(NAME.fullmatch(run), "Unsafe active run id")
    if current["phase"] not in ACTIVE:
        if current["phase"] not in {"CLOSED", "REPORTED"}:
            return None
        prior = WORK / run / "state.json"
        if not prior.exists():
            return None
        previous = read(prior)
        recording = previous["phase"] == "WAIT" and previous["tasks"][-1]["kind"] == "record"
        if previous["phase"] not in {"CLOSED", "REPORTED"} and not recording:
            return None
    path = ROOT / "state/approved-runs" / (run + ".json")
    if not path.is_file():
        return None
    g = read(path)
    require(g["run"] == run and not g.get("fixture"), "Invalid active run grant")
    d = WORK / run
    d.mkdir(exist_ok=True)
    saved = d / "grant.json"
    if not saved.exists():
        write_json(saved, g)
    require(read(saved) == g, "Existing run bound to a different grant")
    return d


def pickup(run, task, owner):
    """Materialize an already assigned Codex task for its currently occupied pane."""
    require(NAME.fullmatch(run) and owner in {"worker", "scribe"}, "Invalid Codex assignment")
    d = WORK / run
    with FileLock(d / "state.lock"):
        require(not read(d / "grant.json").get("auto_worker") or owner != "worker", "This smoke requires automatic worker delivery")
        s = read(d / "state.json")
        current = s["tasks"][-1]
        require(s["phase"] == "WAIT" and (current["id"], current["owner"]) == (task, owner),
                "Not the current assignment")
        folder = task_path(d, current)
        require(not (folder / "reply.json").exists(), "Already acknowledged")
        if not (folder / "prompt.md").exists():
            dispatch(d, read(d / "grant.json"), s, "mailbox")
        print(folder / "prompt.md")


def retry(run, task):
    require(os.environ.get("HERDR_ENV") == "1" and os.environ.get("HERDR_PANE_ID") in {state()["panes"]["conductor"], ROLES["train"]},
            "Only the conductor can reconcile delivery")
    require(NAME.fullmatch(run), "Invalid run")
    d = WORK / run
    with FileLock(d / "state.lock"):
        s = read(d / "state.json")
        t = s["tasks"][-1]
        require(s["phase"] == "WAIT" and t["id"] == task and not (task_path(d, t) / "reply.json").exists(),
                "Task is no longer waiting")
        require(t["kind"] != "queue_issue_grant" or not (task_path(d, t) / "delivery.json").exists(),
                "Conductor already received this scope review")
        t["superseded"] = True
        request(s, t["owner"], t["kind"], t["evidence"])
        write_json(d / "state.json", s)


def serve_once(transport):
    d = active_dir()
    if d:
        # Enter even for a terminal record once after restart: its inbox notification
        # may still need publishing if the train shell died after the state commit.
        path = d / "state.json"
        phase = read(path)["phase"] if path.exists() else None
        old_close = phase in {"CLOSED", "REPORTED"} and not read(path).get("records")
        if old_close or phase not in TERMINAL or not (d / "settled.json").exists():
            outcome = service(d, read(d / "grant.json"), transport, False)
            if outcome in TERMINAL:
                write_json(d / "settled.json", {"phase": outcome})
    research_queue.poll(ROOT, WORK, transport, request, dispatch, validate_grant, ready=transport_ready,
                        notify=deliver_queue_notice)


def verify_smoke_result(d, s):
    """Revalidate the completed attempt on repeated invocation; never relaunch it."""
    worker = next(t for t in s["tasks"] if t["kind"] == "repair")
    receipt = read(task_path(d, worker) / "delivery.json")
    require(receipt == {"task": worker["id"], "channel": "herdr", "pane": ROLES["worker"]},
            "Automatic worker delivery was not acknowledged")
    proof = {"run": d.name, "implementation": pin(d / "implementation.json"), "worker": receipt,
             "final_health": s["history"][-1]["health"], "checkpoint": s["good"], "replies": []}
    for ref in read(pinned(proof["implementation"]))["sources"]:
        pinned(ref)
    for event in s["history"]:
        for key in ("health", "log", "checkpoint", "crash"):
            if event.get(key):
                pinned(event[key])
    for task in s["tasks"]:
        path = task_path(d, task) / "reply.json"
        require(read(path) == task["reply"], "Changed role receipt")
        if task["kind"] == "verify":
            ev = task["evidence"]["smoke"]
            require(read(pinned(ev["health"]))["status"] == "ok" and task["reply"]["data"]["verified"] is True,
                    "Missing independent repair smoke verification")
            pinned(ev["checkpoint"])
        proof["replies"].append(pin(path))
    path = d / "smoke-result.json"
    require(not path.exists() or read(path) == proof, "Smoke evidence differs on replay")
    if not path.exists():
        write_json(path, proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--transport", choices=["herdr", "mailbox"], default="herdr")
        if name == "smoke":
            p.add_argument("--request-id", help="Idempotency key for a fresh automatic worker-delivery smoke")
            p.add_argument("--at", help="Expected implementation commit for this request")
    p = sub.add_parser("reply")
    p.add_argument("folder", type=Path)
    p.add_argument("--result", required=True)
    p.add_argument("--token")
    p.add_argument("--data", required=True, type=json.loads)
    p = sub.add_parser("pickup")
    p.add_argument("run")
    p.add_argument("task")
    p.add_argument("owner", choices=["worker", "scribe"])
    p = sub.add_parser("retry")
    p.add_argument("run")
    p.add_argument("task")
    args = parser.parse_args()
    if args.cmd == "reply":
        folder = args.folder.resolve(strict=True)
        require(folder.is_relative_to(WORK) and folder.parent.name == "tasks", "Outside task mailbox")
        submit(folder, args.result, args.data, args.token)
        return
    if args.cmd == "pickup":
        pickup(args.run, args.task, args.owner)
        return
    if args.cmd == "retry":
        retry(args.run, args.task)
        return
    pane("train")
    WORK.mkdir(parents=True, exist_ok=True)
    with FileLock(WORK / "train-service.lock", timeout=0):
        if args.cmd == "smoke":
            require(bool(args.request_id) == bool(args.at), "Supply both --request-id and --at")
            require(not args.request_id or args.transport == "herdr", "Named smoke requires Herdr")
            d = smoke_dir(args.request_id, args.at)
            outcome = service(d, read(d / "grant.json"), args.transport, True)
            require(outcome == "DONE", f"Smoke stopped: {outcome}")
            s = read(d / "state.json")
            require([e["status"] for e in s["history"]] == ["ok", "crash", "ok"] and
                    s["step"] == 2 and s["tasks"][-1]["owner"] == "scribe", "Incomplete B2 evidence")
            for task in s["tasks"]:
                require("reply" in task, "Missing completion evidence")
            if args.request_id:
                verify_smoke_result(d, s)
            print(f"B2_LOOP_OK {d}", flush=True)
            return
        print("LOOP_WAIT_APPROVED", flush=True)
        last_error = None
        while True:
            try:
                serve_once(args.transport)
                last_error = None
            except (OSError, KeyError, TypeError, ValueError) as error:
                if str(error) != last_error:
                    last_error = str(error)
                    print(f"LOOP_WAIT_INPUT {error}", flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
