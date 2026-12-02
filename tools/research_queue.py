"""Dispatch independently approved candidates. All run permissions come from the pinned roster."""
import hashlib
import json
import os
import re
import subprocess
import uuid
from pathlib import Path

from filelock import FileLock

from legged_gym.run_files import write_json

SESSION = uuid.uuid4().hex
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,75}\Z")
RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\Z")
FINISHED = {"CLOSED", "REPORTED"}
IDLE = {"IDLE", "WAIT_APPROVED", "CLOSED", "REPORTED"}
ACTIVE = {"SCREEN", "FULL", "CONFIRM", "L4", "L5", "L6", "CHECK", "GATE", "RUNNING"}
INSTRUCTIONS = {
    "queue_card": "승인 범위와 기존 lessons를 대조해 ideas/<idea>.md에 카드를 작성. 기존 카드는 대조·재사용. "
                  "card={path,sha256}, facts 반환. 중복 후보는 decline=true, reason, evidence={path,sha256}. "
                  "카드 변경 필요 시 RESULT: NEEDS_APPROVAL, action=revise_env, reason, question.",
    "queue_prepare": "지정 카드에 따라 구현·준비. 실험 실행과 승인 변경 금지. prepare={path,sha256}로 준비 JSON을 "
                     "반환. 필드는 idea, card(동일 핀), commit(전체 SHA), implementation(해당 commit의 저장소 경로), "
                     "smoke(격리 검증 증거 핀), structural(bool). readiness가 지정되면 requires를 인계와 동일하게 넣고, "
                     "checks의 각 지정 키에 {passed,reason,sources:[원자료 핀]}를 넣어라. execution_scope가 있으면 "
                     "실제 카드·구현·비용과 대조해 prepare에 requires(인계한 선행 영수증), scope(권한 record 핀), limits(실제 적용한 원문 조건), "
                     "run_plan(approved·decision 제외, 실제 grant의 모든 필드)을 포함한다. 범위 이탈은 revise_env로 보고한다.",
    "queue_issue_grant": "기존 운영자 원승인과 execution_scope의 변수·측정·비용·중단 규칙을 준비 카드·구현·실행 "
                         "계획·선행 실측과 대조한다. 범위 안이면 prepare.run_plan과 동일한 grant에 approved=true, "
                         "decision=operator_approval을 넣어 지정 grant_path에 작성한다. grant 핀, prepare 핀, "
                         "scope=record 핀, facts를 회신한다. 이 회신으로 scribe 등록·서비스 활성화를 지시한다. "
                         "사람에게 등록을 요청하지 않는다. 범위 이탈만 NEEDS_APPROVAL, action=revise_env, reason, question.",
    "queue_verify_ready": "카드·선행 결과와 준비물의 원자료를 독립 확인한다. 지정된 각 readiness의 실제 "
                          "통과 근거가 모두 맞으면 verified=<prepare 핀>, checks=<확인한 checks>, facts를 반환한다. "
                          "execution_scope가 있으면 실제 run_plan·구현·입력으로 변수·측정·비용·중단 조건을 독립 "
                          "대조한다. 일치 시 scope=record 핀, limits=대조한 조건, facts에 대조값을 반환한다. "
                          "초과는 NEEDS_APPROVAL와 revise_env, reason, question, 자료 누락은 FAIL과 reason으로 보고한다.",
    "queue_review": "승인된 카드 범위에서 제출된 구조 변경을 검토. 허용 시 reviewed=<해당 prepare 핀>, "
                    "facts 반환. 카드 밖 변경은 RESULT: NEEDS_APPROVAL, action=revise_env, reason과 question.",
    "queue_register": "기존 실행 승인·입력·코드·카드를 독립 대조. 지정된 실행 grant 핀 그대로 "
                      "grant={path,sha256}, facts 반환. 서비스가 승인 파일 등록·활성화를 수행한다.",
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text())


def _json_pin(root, path):
    return {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _file(root, ref):
    _check(isinstance(ref, dict) and set(ref) == {"path", "sha256"}, "Expected an approval/evidence file pin")
    path = (root / ref["path"]).resolve()
    _check(path.is_relative_to(root) and path.is_file(), f"Missing or external candidate file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    _check(digest.hexdigest() == ref["sha256"], f"Changed candidate evidence: {path}")
    return path


def _names(value):
    return (isinstance(value, list) and bool(value) and
            all(isinstance(v, str) and ID.fullmatch(v) for v in value) and len(set(value)) == len(value))


def _selector(rule):
    if not isinstance(rule, dict) or not _names(rule.get("gates")):
        return False
    if set(rule) == {"candidate", "gates"}:
        return isinstance(rule["candidate"], str) and ID.fullmatch(rule["candidate"])
    return (set(rule) == {"run", "card", "gates"} and isinstance(rule["run"], str) and RUN.fullmatch(rule["run"])
            and isinstance(rule["card"], dict) and set(rule["card"]) == {"path", "sha256"}
            and isinstance(rule["card"]["path"], str) and isinstance(rule["card"]["sha256"], str)
            and re.fullmatch(r"[a-f0-9]{64}", rule["card"]["sha256"]))


def scientific_card(grant):
    expected = f"ideas/{grant['idea']}.md"
    cards = [p for p in [grant["card"], *grant.get("inputs", [])] if p["path"] == expected]
    _check(not cards or all(ref == cards[0] for ref in cards), "Conflicting scientific card revisions")
    return cards[0] if cards else grant["card"]


def _candidate(root, ref):
    file = _file(root, ref)
    c = _read(file)
    _check(ID.fullmatch(c["id"]) and ID.fullmatch(c["idea"]), "Invalid candidate")
    _check(file == root / "state/candidate-approvals" / (c["id"] + ".json"), "Wrong candidate approval path")
    _check(c["start"] in {"card", "prepare", "ready"} and
           set(c) <= {"id", "idea", "start", "basis", "card", "grant", "after", "after_phase", "requires", "readiness"},
           "Invalid approved candidate plan")
    _file(root, c["basis"])
    if c.get("after"):
        _check(RUN.fullmatch(c["after"]), "Invalid prerequisite run")
    if "after_phase" in c:
        _check(c.get("after") and c["after_phase"] in FINISHED, "Invalid prerequisite outcome")
    if "requires" in c:
        _check(isinstance(c["requires"], list) and c["requires"] and all(_selector(r) for r in c["requires"]),
               "Invalid candidate gate requirement")
    if "readiness" in c:
        _check(_names(c["readiness"]) and c["start"] in {"prepare", "card"},
               "Readiness requires named checks in a CARD or preparation handoff")
    if c["start"] == "prepare":
        _check(_file(root, c["card"]) == root / "ideas" / (c["idea"] + ".md"), "Wrong preparation card")
    _check(c["start"] != "ready" or c.get("grant"), "Ready candidate needs exact execution authority")
    return c


def _roster(root):
    roster = root / "state/approved-candidates.json"
    if not roster.exists():
        return []
    entries = []
    ids = set()
    duplicates = set()
    for ref in _read(roster)["candidates"]:
        try:
            c = _candidate(root, ref)
        except (OSError, ValueError, KeyError, TypeError):
            # A missing/changed approval cannot authorize work or disable an unrelated approved entry.
            continue
        if c["id"] in ids:
            duplicates.add(c["id"])
        ids.add(c["id"])
        entries.append((c, ref))
    return [(c, ref) for c, ref in entries if c["id"] not in duplicates]


def _execution_scope(root, c, ref):
    """A separate operator delegation addresses one already registered preparation plan."""
    file = root / "configs/loop-execution-scopes" / (c["id"] + ".json")
    if not c.get("requires") or c.get("grant") or not file.is_file() or file.resolve() != file:
        return None
    try:
        authority = _read(file)
        lines = (root / "ideas/backlog.md").read_text().splitlines()
    except (OSError, ValueError):
        return None
    if (not isinstance(authority, dict) or authority.get("delegation") != "conductor_issue_within_scope" or
            authority.get("candidate") != ref or authority.get("idea") != c["idea"] or
            authority.get("operator_approval") != c["basis"]):
        return None
    # Scribe updates status elsewhere in the backlog. Bind only the original scientific row.
    for line in lines:
        if hashlib.sha256(line.encode()).hexdigest() == authority.get("limits_row_sha256"):
            cells = [part.strip() for part in line.strip("|").split("|")]
            if len(cells) != 7 or cells[1] != c["idea"] or not all(cells):
                return None
            return dict(record=_json_pin(root, file), operator_approval=c["basis"], source="ideas/backlog.md",
                        limits=dict(zip(("variable", "measurements", "cost", "stop"), cells[3:], strict=True)))
    return None


def _execution_candidate(s):
    c = s["candidate"]
    return dict(c, grant=s["issued_grant"]) if s.get("issued_grant") else c


def _scope_plan(root, s, scope):
    prep = _read(_file(root, s["prepare"]))
    _file(root, s["card"])
    _file(root, prep["smoke"])
    _check(prep["card"] == s["card"] and prep.get("scope") == scope["record"] and
           prep.get("limits") == scope["limits"], "Preparation does not match delegated scope")
    plan = prep.get("run_plan")
    _check(isinstance(plan, dict) and not {"approved", "decision"}.intersection(plan)
           and plan.get("idea") == s["idea"] and scientific_card(plan) == s["card"], "Missing plan for the prepared card")
    evaluation = plan.get("evaluation", {})
    _check(isinstance(evaluation, dict) and isinstance(evaluation.get("driver", {}), dict)
           and prep["commit"] in (plan.get("commit"), evaluation.get("driver", {}).get("commit")),
           "Plan does not bind the prepared implementation commit")
    return plan


def _closed(root, work, run):
    if not isinstance(run, str) or not RUN.fullmatch(run):
        return None
    d = work / run
    if not (d / "settled.json").is_file() or not (d / "state.json").is_file():
        return None
    state = _read(d / "state.json")
    if (state["run"] != run or state["phase"] not in FINISHED or
            _read(d / "settled.json").get("phase") != state["phase"]):
        return None
    records = state.get("records") or {}
    if not records.get("result") or not records.get("report"):
        return None
    for k in ("result", "report"):
        _file(root, records[k])
    return {"run": run, "phase": state["phase"], "result": records["result"], "report": records["report"]}


def _target(root, work, rule):
    """Resolve a future candidate only through its service-recorded activation and exact run authority."""
    if "run" in rule:
        return rule["run"], rule["card"]
    job = "handoff-" + rule["candidate"]
    d = work / job
    saved, intent = _read(d / "state.json"), _read(d / "activation.json")
    candidate = _execution_candidate(saved)
    _check(saved["run"] == job and candidate["id"] == rule["candidate"] and
           candidate["grant"] == intent["grant"], "Unrelated activation intent")
    grant = _grant(root, candidate)
    run = grant["run"]
    _check(run == intent["run"] and _read(root / "state/approved-runs" / (run + ".json")) == grant,
           "Candidate execution authority changed")
    if saved["phase"] == "REGISTERED":
        # serve_once can start the selected run before poll reconciles its final ACTIVATED receipt.
        current = _read(root / "state/loop.json")
        _check(current.get("mode") == "LOOP" and current.get("phase") in ACTIVE and
               (current.get("idea_id"), current.get("run_id")) == (grant["idea"], run) and
               _read(work / run / "grant.json") == grant, "Unpublished candidate selection")
    else:
        _check(saved["phase"] == "ACTIVATED" and saved["active_run"] == run, "Candidate never activated")
    card = scientific_card(grant)
    _check(not saved.get("card") or saved["card"] == card, "Candidate prepared a different scientific card")
    return run, card


def requested_gates(root, work, grant):
    """Name only judgments already requested for this exact run and card by approved successors."""
    names = []
    for candidate, _ in _roster(root):
        for rule in candidate.get("requires", []):
            try:
                run, card = _target(root, work, rule)
                if run != grant["run"] or scientific_card(grant) != card:
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            names.extend(name for name in rule["gates"] if name not in names)
    return names


def _checks(root, checks, names, allowed=None):
    for name in names:
        row = checks[name]
        _check(isinstance(row, dict) and row.get("passed") is True and
               isinstance(row.get("reason"), str) and row["reason"].strip() and
               isinstance(row.get("sources"), list) and row["sources"], f"Missing positive evidence for {name}")
        for ref in row["sources"]:
            _check(allowed is None or ref in allowed, f"Evidence for {name} was not recorded for this run")
            _file(root, ref)


def _gate_proof(root, work, rule):
    run, card = _target(root, work, rule)
    d = work / run
    proof = _closed(root, work, run)
    _check(proof, "Unsettled predecessor")
    grant = _read(d / "grant.json")
    _check(grant["approved"] is True and not grant.get("fixture") and grant["run"] == run and
           grant == _read(root / "state/approved-runs" / (run + ".json")) and scientific_card(grant) == card and
           _file(root, card) == root / "ideas" / (grant["idea"] + ".md"), "Predecessor run/card differs")
    _check(_file(root, proof["result"]) == d / "result.json" and
           _file(root, proof["report"]) == root / "runs" / run / "report.md", "Wrong predecessor records")
    result = _read(d / "result.json")
    _check(result["run"] == run and result["idea"] == grant["idea"] and result["card"] == card and
           result["outcome"] == proof["phase"], "Result/run/card mismatch")
    decision_path = _file(root, result["decision"])
    record = _read(decision_path)
    action = "advance" if result["outcome"] == "CLOSED" else "goal"
    _check(decision_path == root / "decisions" / (run + ".json") and record["run"] == run and
           record["step"] == result["step"] and record["action"] == action and
           record["card"] == card and record["gates"] == result["gates"],
           "Predecessor stopped or lacks a matching scientific decision")
    for ref in result["sources"]:
        _file(root, ref)
    _checks(root, result["gates"], rule["gates"], result["sources"])
    return dict(proof, card=card, grant=_json_pin(root, d / "grant.json"), decision=result["decision"],
                gates={key: result["gates"][key] for key in rule["gates"]})


def _prerequisites(root, work, candidate):
    """None means ineligible. A missing future result leaves the rest of the roster available."""
    try:
        if candidate.get("after"):
            proof = _closed(root, work, candidate["after"])
            if not proof or (candidate.get("after_phase") and proof["phase"] != candidate["after_phase"]):
                return None
        return [_gate_proof(root, work, rule) for rule in candidate.get("requires", [])]
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _available(root, work, current):
    if current.get("mode") != "LOOP" or current.get("phase") in {"NEEDS_APPROVAL", "PAUSED", "STOPPED"}:
        return False
    if current.get("run_id"):
        try:
            settled = _closed(root, work, current["run_id"])
        except (OSError, ValueError, TypeError, KeyError):
            return False
        return settled is not None and current["phase"] in (FINISHED | ACTIVE)
    return current.get("phase") in IDLE


def _readiness(root, s, prep):
    names = s["candidate"].get("readiness", [])
    checks = prep.get("checks", {})
    _check(prep.get("requires") == s.get("requires", []) and set(checks) == set(names),
           "Preparation does not address the assigned dependencies and checks")
    _checks(root, checks, names)
    return checks


def _verified_ready(root, s):
    if not s["candidate"].get("readiness") and not s.get("prepared_scope"):
        return True
    try:
        path = _file(root, s["verified_ready"])
        receipt = _read(path)
        canonical = root / "runs/.research-loop" / s["run"] / "tasks" / receipt["task"] / "reply.json"
        prep = _read(_file(root, s["prepare"]))
        checks = _readiness(root, s, prep)
        return (path == canonical and receipt["owner"] == "scribe" and receipt["result"] == "RESULT: OK" and
                (not s.get("prepared_scope") or (receipt["data"].get("scope") == s["prepared_scope"] and
                                                 receipt["data"].get("limits") == prep["limits"])) and
                receipt["data"]["verified"] == s["prepare"] and receipt["data"]["checks"] == checks)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def consume(root, s, t, data, result, validate):
    """Validate one role acknowledgment. The caller commits this state under the task lock."""
    c = s["candidate"]
    if result != "RESULT: OK":
        if result == "RESULT: NEEDS_APPROVAL" and data.get("action") == "revise_env":
            _check(all(isinstance(data.get(k), str) and data[k].strip() for k in ("reason", "question")),
                   "Card change needs an evidence-based reason and a decision question")
            refs = [c["basis"], t["evidence"]["approval"]]
            if t["evidence"].get("execution_scope"):
                refs.append(t["evidence"]["execution_scope"]["record"])
            refs.extend(s[k] for k in ("card", "prepare") if s.get(k))
            if s["predecessor"]:
                refs.append(s["predecessor"]["result"])
            sources = [str(_file(root, ref).relative_to(root)) for ref in refs]
            s["card_change"] = (f"{c['idea']} / {t['id']}\n{data['reason']}\n{data['question']}\n"
                                + "\n".join(sources))
        s.update(phase="PARKED", reason=data.get("reason") or result)
        return
    kind = t["kind"]
    if kind == "queue_card":
        if data.get("decline") is True:
            _file(root, data["evidence"])
            _check(data.get("reason"), "Missing reason for declined candidate")
            s.update(phase="DECLINED", reason=data["reason"])
            return
        _check(_file(root, data["card"]) == root / "ideas" / (c["idea"] + ".md") and data.get("facts"),
               "Missing approved card evidence")
        s.update(phase="PREPARE", card=data["card"])
    elif kind == "queue_prepare":
        p = _read(_file(root, data["prepare"]))
        _check(p["idea"] == c["idea"] and p["card"] == s["card"] and type(p["structural"]) is bool,
               "Preparation does not match the assigned card")
        _file(root, p["card"])
        _file(root, p["smoke"])
        src = Path(p["implementation"])
        _check(re.fullmatch(r"[0-9a-f]{40,64}", p["commit"]) and not src.is_absolute() and ".." not in src.parts,
               "Invalid implementation commit/path")
        _check(subprocess.run(["git", "cat-file", "-t", f"{p['commit']}:{src}"], cwd=root, capture_output=True,
                              text=True).stdout.strip() == "blob", "Missing committed implementation")
        scope = t["evidence"].get("execution_scope")
        if c.get("readiness") or scope:
            _readiness(root, s, p)
        if scope:
            _check(p.get("scope") == scope["record"] and isinstance(p.get("limits"), dict)
                   and p["limits"].keys() == scope["limits"].keys(), "Missing comparison to operator scope")
            changed = [k for k in scope["limits"] if scope["limits"][k] != p["limits"][k]]
            if changed:
                reason = "Prepared card differs from operator scope: " + ", ".join(changed)
                s.update(phase="PARKED", reason=reason, card_change="\n".join(
                    [c["idea"], reason, "표시된 범위 변경을 승인할까요?", scope["record"]["path"],
                     data["prepare"]["path"], s["card"]["path"]]))
                return
            plan = _scope_plan(root, dict(s, prepare=data["prepare"]), scope)
            # Check the concrete protocol before involving the conductor. No authority is published here.
            validate(dict(plan, approved=True, decision=scope["operator_approval"]),
                     dict(idea_id=c["idea"], run_id=plan["run"], phase="SCREEN"))
            s["prepared_scope"] = scope["record"]
        prepared = "VERIFY_READY" if c.get("readiness") or scope else "PREPARED"
        s.update(phase="REVIEW" if p["structural"] else prepared, prepare=data["prepare"])
    elif kind == "queue_review":
        _check(data.get("reviewed") == s["prepare"] and data.get("facts"), "Missing independent structure review")
        _file(root, s["prepare"])
        s["phase"] = "VERIFY_READY" if c.get("readiness") or s.get("prepared_scope") else "PREPARED"
    elif kind == "queue_verify_ready":
        checks = _readiness(root, s, _read(_file(root, s["prepare"])))
        if s.get("prepared_scope"):
            scope = t["evidence"]["execution_scope"]
            _check(data.get("scope") == s["prepared_scope"] == scope["record"] and data.get("limits") == scope["limits"],
                   "Missing independent scope comparison")
        _check(t["owner"] == "scribe" and data.get("verified") == s["prepare"] and
               data.get("checks") == checks and data.get("facts"), "Missing independent readiness evidence")
        path = root / "runs/.research-loop" / s["run"] / "tasks" / t["id"] / "reply.json"
        _check(_read(path) == t["reply"], "Scribe readiness receipt differs from consumed reply")
        s["verified_ready"] = _json_pin(root, path)
        s["phase"] = "PREPARED"
    elif kind == "queue_issue_grant":
        check_issued_grant(root, s, t, data)
        receipt = root / "runs/.research-loop" / s["run"] / "tasks" / t["id"] / "reply.json"
        _check(_read(receipt) == t["reply"], "Conductor receipt changed")
        s.update(phase="PREPARED", issued_grant=data["grant"], scope_receipt=_json_pin(root, receipt))
    elif kind == "queue_register":
        grant = _execution_candidate(s).get("grant")
        _check(grant and data.get("grant") == grant and data.get("facts"), "Run registration mismatch")
        _file(root, grant)
        s["phase"] = "REGISTERED"
    else:
        raise ValueError(f"Unknown candidate task {kind}")


def _grant(root, c):
    g = _read(_file(root, c["grant"]))
    run = g["run"]
    _check(g["approved"] is True and g["idea"] == c["idea"] and not g.get("fixture") and
           RUN.fullmatch(run) and not run.startswith("handoff-"),
           "Execution grant does not authorize candidate run")
    return g


def check_issued_grant(root, s, t, data):
    ev = t["evidence"]
    scope = ev["execution_scope"]
    _check(t["owner"] == "conductor" and data.get("scope") == scope["record"] and
           data.get("prepare") == s["prepare"] and data.get("facts"), "Missing conductor scope review")
    _check(_file(root, data["grant"]) == root / ev["grant_path"], "Wrong conductor grant path")
    expected = dict(_scope_plan(root, s, scope), approved=True, decision=scope["operator_approval"])
    _check(_grant(root, dict(s["candidate"], grant=data["grant"])) == expected, "Grant differs from reviewed run plan")


def _register_bytes(source, target):
    """Link a complete private file to its final name without replacing another approval."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        tmp = target.parent / (".registration-" + uuid.uuid4().hex)
        try:
            tmp.write_bytes(source)
            try:
                os.link(tmp, target)
            except FileExistsError:
                pass
        finally:
            tmp.unlink(missing_ok=True)
    _check(target.read_bytes() == source, "Conflicting registered run grant")


def _activate(root, work, d, s, validate):
    c = _execution_candidate(s)
    g = _grant(root, c)
    run = g["run"]
    registered = root / "state/approved-runs" / (run + ".json")
    state_path = root / "state/loop.json"
    intent = d / "activation.json"
    with FileLock(str(state_path) + ".lock"):
        current = _read(state_path)
        source = _file(root, c["grant"]).read_bytes()
        _check(hashlib.sha256(source).hexdigest() == c["grant"]["sha256"] and json.loads(source) == g,
               "Grant changed during activation")
        if intent.exists():
            before = _read(intent)
            _check(before["grant"] == c["grant"] and before["run"] == run, "Conflicting activation intent")
            if current.get("run_id") == run and current.get("idea_id") == c["idea"]:
                _check(registered.is_file() and registered.read_bytes() == source, "Changed registered grant")
                s.update(phase="ACTIVATED", active_run=run)
                return
        if not _available(root, work, current):
            return
        if s.get("card"):
            _file(root, s["card"])
            _check(s["card"] == g.get("card") or s["card"] in g.get("inputs", []),
                   "Grant does not bind the prepared card")
        if s.get("prepare"):
            prep = _read(_file(root, s["prepare"]))
            _file(root, prep["smoke"])
            driver = g.get("evaluation", {}).get("driver", {})
            _check(prep["commit"] in {g.get("commit"), driver.get("commit")}, "Grant does not bind the prepared commit")
        projected = dict(current, run_id=run, idea_id=c["idea"], phase="SCREEN")
        validate(g, projected)
        _check(not (work / run).exists(), "Run ID already has a service history")
        if g.get("mode") != "evaluation" and (root / "runs" / run).exists():
            _check(g.get("baseline", {}).get("physical") == run, "Physical run ID already exists")
        # Recheck under the selection lock immediately before publishing an activation.
        ref = next((ref for candidate, ref in _roster(root) if candidate == s["candidate"]), None)
        _check(ref, "Candidate approval was withdrawn")
        if s.get("issued_grant"):
            scope = _execution_scope(root, s["candidate"], ref)
            receipt = _read(_file(root, s["scope_receipt"]))
            _check(scope and receipt["owner"] == "conductor" and receipt["data"]["scope"] == scope["record"]
                   and receipt["data"]["grant"] == c["grant"] and receipt["data"]["prepare"] == s["prepare"]
                   and g == dict(_scope_plan(root, s, scope), approved=True, decision=scope["operator_approval"]),
                   "Delegation, conductor receipt or prepared execution plan changed")
        proof = _prerequisites(root, work, c)
        if proof is None or proof != s.get("requires", []) or not _verified_ready(root, s):
            return
        if intent.exists():
            _check(before["prior"] == [current.get("idea_id"), current.get("run_id"), current["phase"]],
                   "Conductor changed the active selection")
        else:
            write_json(intent, {"run": run, "grant": c["grant"], "prior":
                       [current.get("idea_id"), current.get("run_id"), current["phase"]]})
        _register_bytes(source, registered)
        _check(_read(state_path) == current, "Conductor state changed during registration")
        write_json(state_path, projected)
        s.update(phase="ACTIVATED", active_run=run)


def poll(root, work, transport, request, dispatch, validate, ready=None, notify=None):
    """One nonblocking queue step while the train supervisor holds its single-service lock."""
    current = _read(root / "state/loop.json")
    if current.get("mode") != "LOOP":
        return False
    for c, ref in _roster(root):
        job = "handoff-" + c["id"]
        d = work / job
        path = d / "state.json"
        if path.is_file():
            parked = _read(path)
            if parked["phase"] == "PARKED" and parked.get("card_change"):
                if not parked.get("notice_delivered") and notify:
                    with FileLock(d / "state.lock"):
                        parked = _read(path)
                        if not parked.get("notice_delivered") and notify(d, job, "card-change", parked["card_change"]):
                            parked["notice_delivered"] = True
                            write_json(path, parked)
                # The roster must explicitly withdraw/supersede a parked protocol change.
                return False
        # Recover the post-activation / pre-receipt crash window without selecting a new candidate.
        active_intent = (d / "activation.json").is_file() and _read(d / "activation.json")["run"] == current.get("run_id")
        if not active_intent and not _available(root, work, current):
            continue
        proof = parked.get("requires", []) if active_intent and path.is_file() else _prerequisites(root, work, c)
        if proof is None:
            continue
        d.mkdir(parents=True, exist_ok=True)
        with FileLock(d / "state.lock"):
            if path.exists():
                s = _read(path)
                if proof != s.get("requires", []):
                    # A different valid outcome is not the one the assigned owners received.
                    continue
                _check({k:v for k,v in s["candidate"].items() if k != "grant"} ==
                       {k:v for k,v in c.items() if k != "grant"}, "Changed candidate identity; use a new ID")
                if s.get("candidate", {}).get("grant") != c.get("grant"):
                    _check(s["phase"] == "PREPARED" and not s["candidate"].get("grant"), "Changed execution authority")
                    s["candidate"] = c
            else:
                _check(not (d / "grant.json").exists() or _read(d / "grant.json").get("queue") is True,
                       "Candidate task ID collides with existing run")
                s = dict(run=job, good=None, step=0, ticket=0, tasks=[], candidate=c, idea=c["idea"],
                         phase={"ready":"PREPARED", "prepare":"PREPARE", "card":"CARD"}[c["start"]],
                         predecessor=_closed(root, work, current.get("run_id")), card=c.get("card"),
                         requires=proof)
            g = {"run": job, "idea": c["idea"], "card": s.get("card"), "queue": True}
            if not (d / "grant.json").exists():
                write_json(d / "grant.json", g)
            phase = s["phase"]
            if phase in {"ACTIVATED", "DECLINED", "PARKED"}:
                continue
            scope = _execution_scope(root, c, ref)
            if not active_intent and s.get("prepared_scope") and (not scope or scope["record"] != s["prepared_scope"]):
                continue
            grant = _execution_candidate(s).get("grant")
            if phase == "PREPARED" and not (grant or scope):
                continue
            waiting_issue = phase == "WAIT" and s["tasks"][-1]["kind"] == "queue_issue_grant"
            if waiting_issue and scope != s["tasks"][-1]["evidence"]["execution_scope"]:
                continue
            if (phase in {"PREPARED", "REGISTERED"} or waiting_issue) and not active_intent and not _verified_ready(root, s):
                continue
            evidence = {"approval": ref, "basis": c["basis"], "idea": c["idea"], "card": s.get("card"),
                        "prepare": s.get("prepare"), "previous_run": s["predecessor"]}
            if c.get("requires") or c.get("readiness"):
                evidence.update(requires=proof, readiness=c.get("readiness", []))
                if s.get("verified_ready"):
                    evidence["readiness_receipt"] = s["verified_ready"]
            if scope:
                evidence["execution_scope"] = scope
            if s.get("scope_receipt"):
                evidence["conductor_receipt"] = s["scope_receipt"]
            if phase == "WAIT":
                task = s["tasks"][-1]
                folder = d / "tasks" / task["id"]
                sent, reply = folder / "sent.json", folder / "reply.json"
                if not sent.exists():
                    s["sender"] = SESSION
                elif (transport == "herdr" and not waiting_issue and not reply.exists() and s.get("sender") != SESSION
                        and ready and ready(task["owner"])):
                    task["superseded"] = True
                    request(s, task["owner"], task["kind"], task["evidence"])
                    s["tasks"][-1]["logical_id"] = task.get("logical_id", task["id"])
                    s["sender"] = SESSION
                    # Publish the new owner ticket before any delivery can produce a reply.
                    write_json(path, s)
                    return True
                if waiting_issue:
                    if sent.exists() and not reply.exists():
                        return False
                    with FileLock(str(root / "state/loop.json") + ".lock"):
                        if (not _available(root, work, _read(root / "state/loop.json"))
                                or (c, ref) not in _roster(root) or _execution_scope(root, c, ref) != scope
                                or _prerequisites(root, work, c) != proof or not _verified_ready(root, s)):
                            continue
                        _scope_plan(root, s, scope)
                        progressed = dispatch(d, g, s, transport)
                else:
                    progressed = dispatch(d, g, s, transport)
                if s["phase"] == "NEEDS_APPROVAL":
                    s["phase"] = "PARKED"
                if not progressed and path.exists() and _read(path) == s:
                    return False
            elif phase == "REGISTERED":
                _activate(root, work, d, s, validate)
            elif phase == "PREPARED":
                if grant:
                    _grant(root, _execution_candidate(s))
                    evidence["grant"] = grant
                    request(s, "scribe", "queue_register", evidence)
                elif not s.get("prepared_scope"):
                    # An earlier service may have completed preparation before this delegation existed.
                    request(s, "worker", "queue_prepare", evidence)
                else:
                    _scope_plan(root, s, scope)
                    evidence["grant_path"] = str((d / "execution-grant.json").relative_to(root))
                    request(s, "conductor", "queue_issue_grant", evidence)
            else:
                role, kind = {"CARD": ("reviewer", "queue_card"), "PREPARE": ("worker", "queue_prepare"),
                              "VERIFY_READY": ("scribe", "queue_verify_ready"),
                              "REVIEW": ("reviewer", "queue_review")}[phase]
                request(s, role, kind, evidence)
            write_json(path, s)
            return True
    return False
