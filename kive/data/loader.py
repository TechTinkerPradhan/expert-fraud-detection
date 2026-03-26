"""JSONL read/write utilities."""

import json
from pathlib import Path


def read_jsonl(path: str) -> list:
    """Read a JSONL file and return a list of dicts."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(data: list, path: str):
    """Write a list of dicts to a JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


def read_json(path: str, default=None):
    """Read a JSON file, returning default if not found."""
    p = Path(path)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def write_json(data, path: str):
    """Write data to a JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
