#!/usr/bin/env bash
# Materialize the upstream plugin in this checkout, without a marketplace or user config.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=7a583913eb1b8d1a0ee76753d1a2cf072e7b54f9
dest=.pstack/upstream
if [[ ! -d $dest ]]; then
    mkdir -p .pstack
    tmp=$(mktemp -d .pstack/download-XXXXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    git -C "$tmp" init -q
    git -C "$tmp" remote add origin https://github.com/cursor/plugins.git
    git -C "$tmp" sparse-checkout set harness/pstack/claude-code
    git -C "$tmp" fetch -q --depth=1 --filter=blob:none origin "$rev"
    git -C "$tmp" checkout -q --detach FETCH_HEAD
    python3 - "$tmp" "$dest" <<'PYTHON'
import os
import sys
from pathlib import Path

try:
    os.rename(sys.argv[1], sys.argv[2])
except OSError:
    if not Path(sys.argv[2]).is_dir():
        raise
PYTHON
fi
test "$(git -C "$dest" rev-parse HEAD)" = "$rev"
test -z "$(git -C "$dest" status --porcelain -- harness/pstack/claude-code)"
plugin="$PWD/$dest/harness/pstack/claude-code"
test -s "$plugin/skills/sharpen/SKILL.md"
test -s "$plugin/skills/poteto-mode/playbooks/autopilot-full.md"
printf 'PSTACK_READY %s\n' "$plugin"
