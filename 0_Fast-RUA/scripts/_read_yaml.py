#!/usr/bin/env python3
"""Strict YAML value reader for Fast-RUA shell launchers (backed by PyYAML).

Usage:
  python3 scripts/_read_yaml.py <file.yaml> <dotted.key> [default]
  python3 scripts/_read_yaml.py <file.yaml> --list <dotted.key>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        "PyYAML is required to parse Fast-RUA YAML configs. "
        "Install it (`pip install pyyaml`) or set YAML_PYTHON=/path/to/python-with-pyyaml."
    ) from exc


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"YAML config not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SystemExit(f"Failed to parse YAML config {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def lookup(data: dict[str, Any], dotted: str) -> tuple[bool, Any]:
    cur: Any = data
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _format_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (dict, list)):
        return json.dumps(val, separators=(", ", ": "))
    return str(val)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: _read_yaml.py <file.yaml> [--list] <dotted.key> [default]", file=sys.stderr)
        return 2
    path = Path(argv[1])
    as_list = False
    idx = 2
    if argv[idx] == "--list":
        as_list = True
        idx += 1
    if len(argv) <= idx:
        print("usage: _read_yaml.py <file.yaml> [--list] <dotted.key> [default]", file=sys.stderr)
        return 2
    key = argv[idx]
    default = argv[idx + 1] if len(argv) > idx + 1 else ""
    data = load_yaml(path)
    found, val = lookup(data, key)
    if not found or val is None:
        if not as_list and default:
            print(default)
        return 0
    if as_list:
        if not isinstance(val, list):
            raise SystemExit(f"Expected YAML list at {path}:{key}, got {type(val).__name__}")
        for item in val:
            if not isinstance(item, str):
                raise SystemExit(f"Expected string items in {path}:{key}, got {type(item).__name__}")
            print(item)
    else:
        print(_format_value(val))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
