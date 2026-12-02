"""Inspect a committed PPO chunk and atomically publish health.json.

Optional --card (default runs/<id>/card.json) is JSON. Its "health" object
maps kill, goal, unstable or plateau to a nonempty list of conditions (AND).
E.g. {"health":{"goal":[{"metric":"report.passed","op":"==","value":true}]}}
when the card designates that existing evaluation verdict as its goal.
Supply that checkpoint's existing evaluation JSON with --report. Use a dotted
report field or training.<TensorBoard tag> as a metric. Missing evidence
leaves the rule pending. No default kill or goal thresholds are applied.
"""

import argparse
import json
import math
import operator
import re
from pathlib import Path

from filelock import FileLock
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from legged_gym.run_files import completed_chunks, write_json

OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
       ">": operator.gt, ">=": operator.ge}
STATUSES = ("kill", "goal", "unstable", "plateau")


def training_metrics(chunk):
    checkpoint = Path(chunk["checkpoint"]).resolve(strict=True)
    events = EventAccumulator(str(checkpoint.parent), size_guidance={"scalars": 0}).Reload()
    latest, rewards, nonfinite = {}, [], set()
    for tag in events.Tags()["scalars"]:
        if tag.endswith("/time"):  # wall-clock series use a different step axis
            continue
        values = [e for e in events.Scalars(tag) if e.step < chunk["step"]]
        if not values:
            continue
        if any(not math.isfinite(e.value) for e in values if e.step >= chunk["start"]):
            nonfinite.add(tag)
        if values[-1].step == chunk["step"] - 1:
            latest[tag] = values[-1].value
        if tag == "Train/mean_reward":
            rewards = values
    return latest, rewards, sorted(nonfinite)


def match_card(rules, evidence):
    if not isinstance(rules, dict) or set(rules) - set(STATUSES):
        raise ValueError("card.health accepts kill, goal, unstable and plateau rules")
    pending = []
    for status in STATUSES:
        if status not in rules:
            continue
        conditions = rules[status]
        if not isinstance(conditions, list) or not conditions:
            raise ValueError(f"card.health.{status} requires at least one condition")
        matches = []
        for condition in conditions:
            metric, compare, target = condition["metric"], OPS[condition["op"]], condition["value"]
            value = evidence
            for key in metric.split("."):
                value = value.get(key) if isinstance(value, dict) else None
            if value is None:
                pending.append(metric)
                matches.append(False)
            elif type(value) in (bool, str) and type(value) is type(target) and compare in (operator.eq, operator.ne):
                matches.append(compare(value, target))
            elif (type(value) in (int, float) and type(target) in (int, float)
                  and math.isfinite(value) and math.isfinite(target)):
                matches.append(compare(value, target))
            else:
                raise ValueError(f"Invalid card comparison for {metric}")
        if all(matches):
            return status, f"card.health.{status}", pending
    return None, None, pending


def reward_tail(rewards, chunk, previous):
    tail = [event for event in rewards if chunk["start"] <= event.step < chunk["step"]]
    start = chunk["start"]
    for earlier in reversed(previous):
        if len(tail) >= 20 or earlier["step"] != start:
            break
        _, samples, _ = training_metrics(earlier)
        tail = [e for e in samples if earlier["start"] <= e.step < start] + tail
        start = earlier["start"]
    return tail[-20:]


def inspect_run(directory, card=None, report=None, previous=None):
    manifest = json.loads((directory / "run.json").read_text())
    chunks = completed_chunks(directory)
    chunk = chunks[-1] if chunks else None
    result = dict(run_id=manifest["run_id"], step=chunk["step"] if chunk else 0)
    crash = directory / "crash.txt"
    if crash.is_file():
        # RSL raises before publishing the failing chunk on nonfinite observations/rewards.
        exceptions = re.split(r"(?m)^(\w+(?:Error|Interrupt)):", crash.read_text())
        if len(exceptions) >= 3 and exceptions[-2] in {"ValueError", "RuntimeError", "FloatingPointError"}:
            if re.search(r"\b(?:nan|inf|infinity|non[- ]?finite)\b", exceptions[-1], re.I):
                return dict(result, status="nan", reason="nonfinite exception in crash.txt")
        return dict(result, status="crash", reason="crash.txt")
    if chunk is None:
        return dict(result, status="ok", reason="awaiting first checkpoint")

    latest, rewards, nonfinite = training_metrics(chunk)
    result["checkpoint"] = chunk["checkpoint"]
    if nonfinite:
        return dict(result, status="nan", reason="nonfinite training metrics", metrics=nonfinite)
    if not latest:
        raise ValueError(f"No TensorBoard scalars for completed step {chunk['step']}")
    if card is None and (directory / "card.json").is_file():
        card = directory / "card.json"
    rules = json.loads(card.read_text())["health"] if card else {}
    evaluation = json.loads(report.read_text()) if report else {}
    if "checkpoint" in evaluation and Path(evaluation["checkpoint"]).resolve() != Path(chunk["checkpoint"]):
        raise ValueError("Evaluation report refers to a different checkpoint")
    status, reason, pending = match_card(rules, {"training": latest, "report": evaluation})
    if card:
        result["card"] = str(card)
    if report:
        result["report"] = str(report)
    if pending:
        result["missing_metrics"] = sorted(set(pending))
    if status:
        return dict(result, status=status, reason=reason)
    if latest.get("Policy/mean_std", 1) <= 0:
        return dict(result, status="unstable", reason="nonpositive Policy/mean_std")
    # Advisory only. Require twenty consecutive logged updates at the same reward.
    tail = rewards[-20:] if previous is None else reward_tail(rewards, chunk, previous)
    if (len(tail) == 20 and tail[-1].step == chunk["step"] - 1 and
            all(v.step == tail[0].step + i and v.value == tail[0].value for i, v in enumerate(tail))):
        return dict(result, status="plateau", reason="Train/mean_reward unchanged for 20 updates")
    return dict(result, status="ok", reason="finite training metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--run-id", "--run_id", help="ID under runs/")
    run.add_argument("--run-dir", type=Path, help="Existing workspace run directory")
    parser.add_argument("--card", type=Path)
    parser.add_argument("--report", type=Path, help="Existing evaluation JSON for the current checkpoint")
    parser.add_argument("--previous-chunks", type=Path, help="Verified contiguous checkpoint lineage for the reward trend")
    args = parser.parse_args()
    if args.run_id is not None and (not args.run_id or Path(args.run_id).name != args.run_id or args.run_id == ".."):
        parser.error("--run-id must be a single directory name")
    directory = args.run_dir or Path("runs") / args.run_id
    if not (directory / "run.json").is_file():
        parser.error(f"No workspace run manifest in {directory}")
    with FileLock(directory / ".health.lock"):
        previous = json.loads(args.previous_chunks.read_text()) if args.previous_chunks else None
        result = inspect_run(directory, args.card, args.report, previous)
        write_json(directory / "health.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
