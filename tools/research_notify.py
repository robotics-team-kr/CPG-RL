"""Publish scientific decisions to the local Herdr user interface with delivery receipts."""
import json
import time

from legged_gym.run_files import write_json


def deliver(directory, run, key, text, once, conductor_ready, now=time.time):
    box = directory / "notifications" / key
    box.mkdir(parents=True, exist_ok=True)
    receipt = box / "delivered.json"
    if receipt.is_file():
        return True
    event = f"{run}/{key}"
    payload = box / "message.json"
    if not payload.exists():
        write_json(payload, {"id": event, "body": text})
    body = json.loads(payload.read_text())["body"]
    retry = box / "retry.json"
    progress = json.loads(retry.read_text()) if retry.exists() else {"n": 0, "after": 0, "channel": "toast"}
    if now() < progress["after"]:
        return False
    channel = progress["channel"]
    if channel == "conductor" and not conductor_ready():
        return False
    name = f"{progress['n']:03d}-{channel}"
    if channel == "toast":
        argv = ["herdr", "notification", "show", event, "--body", body]
    else:
        argv = ["herdr", "agent", "prompt", "w1:p1",
                f"연구 결과 알림 [{event}]. 이 메시지를 현재 사용자에게 한 번 표시하라.\n{body}"]
    # once retains subprocess stdout even if the supervisor dies after transport acceptance.
    log = box / (name + ".log")
    try:
        once(box, name, argv)
    except FileNotFoundError:
        # exec failed before a child existed. Recheck availability on the next pass.
        write_json(retry, {"n": progress["n"] + 1, "after": now() + 10, "channel": channel})
        return False
    try:
        packet = json.loads(log.read_text())
    except (OSError, ValueError):
        packet = {}
    result = packet.get("result") or {}
    shown = result.get("shown") is True if channel == "toast" else (
        (result.get("agent") or {}).get("pane_id") == "w1:p1")
    if shown:
        write_json(receipt, {"id": event, "channel": channel, "response": log.name, "time": now()})
        return True
    # Only a definite rejection allows another external submission. A missing ACK
    # stays here for reconciliation instead of producing a second human message.
    error = packet.get("error") or {}
    rejected = isinstance(error, dict) and error.get("code") in {"agent_not_running", "agent_not_found", "agent_blocked", "pane_not_found"}
    if result.get("shown") is False or rejected:
        write_json(retry, {"n": progress["n"] + 1, "after": now() + 10, "channel": "conductor"})
    elif not (box / "uncertain.json").exists():
        write_json(box / "uncertain.json", {"id": event, "channel": channel, "response": log.name})
    return False
