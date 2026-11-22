"""Workspace records published only after a complete PPO checkpoint."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def publish(path, contents):
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(contents)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    publish(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def completed_chunks(directory):
    paths = (p for p in (directory / "chunks").glob("*.json") if p.stem.isdecimal())
    return [json.loads(p.read_text()) for p in sorted(paths, key=lambda p: int(p.stem))]
