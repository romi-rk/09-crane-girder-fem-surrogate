"""Provenance records: what produced a result, so every number can be traced back.

A record holds the time, the Python and package versions, the CalculiX version and
SHA256 hashes of the input and output files. It is written as JSON next to the result.
"""
from __future__ import annotations

import datetime
import functools
import hashlib
import importlib.metadata as md
import json
import platform
import re
import subprocess

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "joblib"]


TEXT_TYPES = (".csv", ".json", ".inp", ".dat", ".md", ".txt", ".py")


def sha256(path: str) -> str:
    """SHA256 of a file. Text files are hashed with LF line endings, so the hash stays the
    same when Git on Windows converts line endings (REVIEW.md, D14)."""
    with open(path, "rb") as f:
        data = f.read()
    if path.lower().endswith(TEXT_TYPES):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


@functools.lru_cache(maxsize=None)
def ccx_version(ccx: str) -> str:
    try:
        out = subprocess.run([ccx, "-v"], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"Version\s+(\S+)", out)
        return m.group(1) if m else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "not available"


def environment(ccx: str | None = None) -> dict:
    pk = {}
    for p in PACKAGES:
        try:
            pk[p] = md.version(p)
        except md.PackageNotFoundError:
            pk[p] = "not installed"
    env = dict(python=platform.python_version(), platform=platform.platform(), packages=pk)
    if ccx:
        env["calculix"] = dict(executable=ccx, version=ccx_version(ccx))
    return env


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def write(path: str, record: dict) -> None:
    rec = dict(created_utc=now(), **record)
    with open(path, "w") as f:
        json.dump(rec, f, indent=2, default=str)
