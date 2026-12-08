"""Reproducibility metadata (§13): package versions, code hash, file hashes."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in ("numpy", "scipy", "casadi", "torch", "highway-env", "gymnasium"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def code_hash() -> str:
    """IntMPC is not a git repo: hash of all source files stands in for the code revision."""
    h = hashlib.sha1()
    for f in sorted(list((ROOT / "intmpc").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def file_hash(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
