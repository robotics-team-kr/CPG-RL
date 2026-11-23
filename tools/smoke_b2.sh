#!/usr/bin/env bash
# Run from the repository root in the designated training shell.
set -euo pipefail
[[ ${HERDR_PANE_ID:-} == w1:p5 ]] || { echo "Use the train shell w1:p5" >&2; exit 2; }
if [[ ${1:-} == --loop ]]; then
    shift
    exec .venv/bin/python tools/research_loop.py smoke "$@"
fi
mkdir -p runs
directory=$(mktemp -d runs/b2-smoke-XXXXXXXX)
id=${directory##*/}
echo "B2_SMOKE_RUN $directory"
py=.venv/bin/python
train=("$py" train.py --run-id "$id" --task mini_cheetah_allgaits --headless
       --rl_device cpu --num_envs 4 --num_threads 1 --torch_threads 1 --seed 40 --chunk-size 1)
health=("$py" tools/health_check.py --run-id "$id")

"${train[@]}" --max_iterations 2 --resume auto >"$directory/first.log" 2>&1
grep -Fxq 'CHUNK_DONE 1' "$directory/first.log"
grep -Fxq 'CHUNK_DONE 2' "$directory/first.log"
grep -Fxq RUN_FINISHED "$directory/first.log"
"${health[@]}" >"$directory/first-health.json"
original=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$directory/chunks/2.json")
shasum -a 256 "$original" >"$directory/before-resume.sha256"

# A bad gait exercises the exception path before any additional PPO update.
if "${train[@]}" --resume auto --max_iterations 1 --gait b2-invalid >"$directory/fault.log" 2>&1; then
    exit 1
fi
grep -Fxq RUN_CRASHED "$directory/fault.log"
grep -q 'Traceback (most recent call last)' "$directory/crash.txt"
"${health[@]}" >"$directory/fault-health.json"

"${train[@]}" --resume auto --max_iterations 1 >"$directory/resume.log" 2>&1
grep -Fxq 'CHUNK_DONE 3' "$directory/resume.log"
grep -Fxq RUN_FINISHED "$directory/resume.log"
"${health[@]}" >"$directory/resume-health.json"
shasum -a 256 -c "$directory/before-resume.sha256"
"$py" - "$directory" <<'PY'
import json
import sys
from pathlib import Path

import torch

directory = Path(sys.argv[1])
for filename, expected in [("first-health", ("ok", 2)), ("fault-health", ("crash", 2)),
                           ("resume-health", ("ok", 3)), ("health", ("ok", 3))]:
    actual = json.loads((directory / f"{filename}.json").read_text())
    assert (actual["status"], actual["step"]) == expected, actual
for step in (1, 2, 3):
    chunk = json.loads((directory / "chunks" / f"{step}.json").read_text())
    checkpoint = Path(chunk["checkpoint"])
    assert checkpoint.is_relative_to(directory.resolve())
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["infos"]["legged_gym"]["next_iteration"] == step
    config = json.loads((checkpoint.parent / "run_config.json").read_text())
    assert config["task"] == "mini_cheetah_allgaits" and config["env"]["env"]["num_envs"] == 4
assert not (directory / "crash.txt").exists()
assert list(directory.glob("crash-*.txt"))
PY
echo "B2_SMOKE_OK $directory" | tee "$directory/smoke.ok"
