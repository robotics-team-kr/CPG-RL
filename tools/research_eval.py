"""Run a pinned, zero-update SCREEN and preserve its native evidence for the research loop."""
import csv
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from legged_gym.run_files import write_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def pin(root, path):
    return {"path": str(path.relative_to(root)), "sha256": digest(path)}


def inside(root, name):
    path = (root / name).resolve()
    check(not Path(name).is_absolute() and path.is_relative_to(root) and path != root, f"Outside evaluation scope: {name}")
    return path


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def validate(root, g):
    """The caller separately checks active run authority. All code and inputs are pinned here."""
    check(set(g) == {"mode", "approved", "idea", "run", "commit", "decision", "card", "inputs", "seeds", "evaluation"}
          and g["mode"] == "evaluation" and g["approved"] is True, "Invalid evaluation-only grant")
    check(isinstance(g["run"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", g["run"]), "Invalid run")
    seeds = g["seeds"]
    check(isinstance(seeds, list) and seeds and all(type(seed) is int for seed in seeds)
          and len(set(seeds)) == len(seeds), "Invalid evaluation seeds")
    check(git(root, "rev-parse", "HEAD").decode().strip() == g["commit"], "Evaluation runtime commit changed")
    paths = set()
    for ref in [g["card"], g["decision"], *g["inputs"]]:
        path = inside(root, ref["path"])
        expected = ref["sha256"]
        if expected is None and ref in g["inputs"]:
            check(not path.exists(), f"Expected removed runtime input: {path}")
        else:
            check(path.is_file() and digest(path) == expected, f"Changed evaluation input: {path}")
        paths.add(str(path.relative_to(root)))
    for args in (["diff", "--name-only", "-z", "HEAD"], ["ls-files", "-zo", "--exclude-standard"]):
        names = git(root, *args, "--", "legged_gym", "resources").split(b"\0")
        check(all(os.fsdecode(n) in paths for n in names if n), "Pin dirty evaluation runtime inputs")
    spec = g["evaluation"]
    check(set(spec) == {"format", "driver", "argv", "marker", "output"}, "Invalid evaluation protocol")
    tree = (root / spec["driver"]["worktree"]).resolve()
    registered = {Path(os.fsdecode(row[9:])).resolve() for row in git(root, "worktree", "list", "--porcelain", "-z")
                  .split(b"\0") if row.startswith(b"worktree ")}
    check(tree in registered, "Driver must be in a registered worktree of this repository")
    driver = spec["driver"]
    script = inside(tree, driver["path"])
    check(git(tree, "rev-parse", "HEAD").decode().strip() == driver["commit"] and script.suffix == ".py"
          and digest(script) == driver["sha256"] and
          hashlib.sha256(git(tree, "show", f"HEAD:{script.relative_to(tree)}")).hexdigest() == driver["sha256"],
          "Evaluation driver does not match its approved commit and digest")
    check(script.relative_to(tree).as_posix() not in {"train.py", "legged_gym/scripts/train.py",
                                                      "legged_gym/scripts/train_coop.py", "tools/research_loop.py"},
          "Training and orchestration entrypoints are not native evaluators")
    if tree != root:
        # A sibling module can change the pinned entry point's behavior even when its own bytes match.
        py_sources = str(script.parent.relative_to(tree) / "*.py")
        check(not git(tree, "diff", "--name-only", "HEAD", "--", py_sources) and
              not git(tree, "ls-files", "--others", "--exclude-standard", "--", py_sources),
              "Uncommitted Python dependency in the evaluation driver worktree")
    check(isinstance(spec["argv"], list) and all(isinstance(x, str) for x in spec["argv"]), "Malformed evaluator argv")
    check(isinstance(spec["marker"], str) and "{run}" in spec["marker"] and len(spec["marker"].splitlines()) == 1,
          "Expected a single native completion marker bound to the run")
    check(spec["format"] in {"seed_reports", "i1_screen"}, "Unknown native evaluation format")
    inside(inside(root, f"runs/{g['run']}"), spec["output"])
    if g["idea"] == "I1-tension" or script.name == "i1_tension.py" or spec["format"] == "i1_screen":
        check(spec["format"] == "i1_screen" and script.relative_to(tree).as_posix() == "tools/i1_tension.py" and
              g["run"] == "I1-tension-" + driver["commit"][:12] and g["seeds"] == [40, 41, 42]
              and spec["argv"] == ["screen"] and spec["marker"] == "I1_SCREEN_DONE {run} 63/63"
              and spec["output"] == "screen/screen.json", "I1 must use its existing native SCREEN protocol")
        check(f"runs/{g['run']}/smoke/reference.json" in paths and "configs/coop_energy_scenarios.json" in paths,
              "I1 needs the accepted native reference and scenario manifest pinned in inputs")
    return script


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def i1_results(root, g, raw):
    driver = g["evaluation"]["driver"]
    reference = json.loads((root / "runs" / g["run"] / "smoke/reference.json").read_text())
    provenance = reference["provenance"]
    inputs = {item["path"]: item["sha256"] for item in g["inputs"]}
    check(raw["reference"] == reference and raw["provenance"] == provenance and reference["updates"] == 0
          and finite(reference["reference"]) and provenance["runtime_commit"] == g["commit"]
          and provenance["driver_commit"] == driver["commit"] and provenance["driver_sha256"] == driver["sha256"]
          and provenance["inputs"] and all(inputs.get(p) == h for p, h in provenance["inputs"].items()),
          "I1 reference or native run identity differs from the approved inputs")
    configs = [p for p in provenance["inputs"] if Path(p).name == "run_config.json"]
    check(len(configs) == 1, "Expected I1's frozen base config")
    contract = json.loads(inside(root, configs[0]).read_text())["contract"]
    control_dt = contract["sim_dt"] * contract["decimation"]
    check(finite(control_dt) and control_dt > 0, "Invalid frozen base control timestep")
    manifest = json.loads((root / "configs/coop_energy_scenarios.json").read_text())
    scenarios = {case["id"]: case["terrain_seed"] for case in manifest["scenarios"]}
    check(len(scenarios) == 7 and len(manifest["scenarios"]) == 7, "Expected I1's seven registered scenarios")
    grid = set(itertools.product((0.05, 0.07, 0.09), scenarios, g["seeds"]))
    rows = {}
    for cell in raw["cells"]:
        key = (cell["clearance_floor_m"], cell["scenario"], cell["rollout_seed"])
        check(key in grid and key not in rows and cell["terrain_seed"] == scenarios[key[1]]
              and type(cell["rollout_seed"]) is int and type(cell["episodes"]) is int and cell["episodes"] == 1
              and type(cell["steps"]) is int and cell["steps"] > 0
              and all(finite(cell[k]) for k in ("energy_pos", "task_rate", "energy_rate", "task_sum", "energy_cost_sum"))
              and cell["task_rate"] == cell["task_sum"] / cell["steps"]
              and cell["energy_rate"] == cell["energy_cost_sum"] / cell["steps"]
              and all(type(cell[k]) is bool for k in ("completed", "failure", "timeout"))
              and (cell["cot"] is None or finite(cell["cot"])), "Invalid or duplicate native I1 cell")
        cell_dir = inside(root, f"runs/{g['run']}/screen/f{round(100*key[0]):02d}-{key[1]}-s{key[2]}")
        check(json.loads((cell_dir / "cell.json").read_text()) == cell, "I1 aggregate differs from cell.json")
        native = json.loads((cell_dir / "eval_manifest.json").read_text())
        cases = native["scenarios"]["scenarios"]
        check(len(cases) == 1 and (cases[0]["id"], cases[0]["seed"], cases[0]["terrain_seed"]) ==
              (key[1], key[2], cell["terrain_seed"]) and native["code_commit"] == g["commit"]
              and native["source_sha256"] == provenance["runtime_source_sha256"], "I1 native scenario mismatch")
        with (cell_dir / "metrics_per_episode.csv").open(newline="") as stream:
            episodes = list(csv.DictReader(stream))
        check(len(episodes) == 1, "Expected one native I1 episode")
        episode = episodes[0]
        progress, cot = float(episode["progress"]), float(episode["cot"])
        eligible = cell["completed"] and progress > 1
        check(episode["scenario"] == key[1] and int(episode["scenario_seed"]) == key[2] and
              all(episode[k] == str(cell[k]) for k in ("completed", "failure", "timeout")) and
              float(episode["energy_pos"]) == cell["energy_pos"] and finite(progress) and
              ((eligible and finite(cot) and cot == cell["cot"]) or
               (not eligible and math.isnan(cot) and cell["cot"] is None)) and
              float(episode["duration"]) == cell["steps"] * control_dt, "I1 native episode mismatch")
        for field in ("task_sum", "task_rate", "energy_cost_sum", "energy_rate", "steps"):
            if field in episode:
                check(float(episode[field]) == cell[field], f"I1 native episode {field} differs")
        rows[key] = cell
    check(rows.keys() == grid, "Incomplete I1 63-cell screen")
    # Descriptive paired values from the two flat scenarios of the approved card.
    # Its CI, perturbation and reward predicates remain the reviewer's decision.
    comparisons = []
    for seed in g["seeds"]:
        pair = [sum(rows[height, scenario, seed]["energy_pos"] for scenario in ("flat_walk", "flat_trot")) / 2
                for height in (0.05, 0.09)]
        comparisons.append(dict(seed=seed, metric="flat mean positive energy (0.09 m vs 0.05 m)",
                                value=pair[1], control=pair[0]))
    return comparisons, "review", len(rows)


def seed_results(g, raw):
    rows = raw["results"]
    check(raw["run_id"] == g["run"] and isinstance(rows, list) and
          all(type(row["seed"]) is int for row in rows) and sorted(r["seed"] for r in rows) == sorted(g["seeds"]),
          "Native evaluation seed/run mismatch")
    verdict = raw.get("verdict", "review")
    check(verdict in {"review", "goal", "screen_fail"}, "Unsupported native verdict")
    for row in rows:
        check(isinstance(row["metric"], str) and row["metric"].strip()
              and finite(row["value"]) and finite(row["control"]), "Missing native seed comparison")
        check("passed" not in row or type(row["passed"]) is bool, "Invalid native passed field")
    if verdict == "goal":
        check(len(rows) == 3 and all(row.get("passed") is True for row in rows), "Goal requires three passing seeds")
    return rows, verdict, len(rows)


def execute(root, d, g, once):
    """Use the existing subprocess journal. A lost exit requires native completion evidence."""
    script = validate(root, g)
    spec = g["evaluation"]
    folder = d / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    output = inside(inside(root, f"runs/{g['run']}"), spec["output"])
    argv = [sys.executable, "-B", str(script),
            *[x.replace("{run}", g["run"]).replace("{output}", str(output)) for x in spec["argv"]]]
    mark = spec["marker"].replace("{run}", g["run"])
    recorded = folder / "invocation.json"
    expected = dict(grant=g, argv=argv, marker=mark, output=str(output.relative_to(root)))
    if recorded.exists():
        check(json.loads(recorded.read_text()) == expected, "Evaluation invocation changed during replay")
    else:
        check(not output.exists(), "Unclaimed native evaluation output already exists")
        write_json(recorded, expected)
    check(not output.exists() or (folder / "screen.log").exists(), "Unowned output after evaluation reservation")
    code = once(folder, "screen", argv)
    log = folder / "screen.log"
    lines = log.read_text(errors="replace").splitlines()
    if any(line.startswith("I1_STOP") for line in lines):
        raise ValueError("Native I1_STOP; see evaluation/screen.log and resolve the card/protocol before retry")
    check(code in (None, 0) and lines and lines[-1].strip() == mark and output.is_file(),
          f"Native SCREEN incomplete; reconcile {log}")
    raw = json.loads(output.read_text())
    if spec["format"] == "i1_screen":
        rows, verdict, count = i1_results(root, g, raw)
    else:
        rows, verdict, count = seed_results(g, raw)
    source = pin(root, output)
    refs = []
    for row in sorted(rows, key=lambda x: g["seeds"].index(x["seed"])):
        projection = {k: row[k] for k in ("seed", "metric", "value", "control", "passed") if k in row}
        comparison = dict(run_id=g["run"], step=0, source=source, **projection)
        path = folder / f"seed-{row['seed']}.json"
        if path.exists():
            check(json.loads(path.read_text()) == comparison, "Native evaluation evidence changed during replay")
        else:
            write_json(path, comparison)
        refs.append(pin(root, path))
    event = dict(status="ok", step=0, raw=source, log=pin(root, log), seeds=g["seeds"], count=count,
                 comparisons=refs, verdict=verdict, invocation=pin(root, recorded))
    receipt = folder / "result.json"
    if receipt.exists():
        check(json.loads(receipt.read_text()) == event, "Native SCREEN receipt disagrees with its inputs")
    else:
        write_json(receipt, event)
    return event
