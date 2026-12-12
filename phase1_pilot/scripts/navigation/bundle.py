"""Prepare a small reproducible CPU job from committed sources, without user data."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .archive import ARCHIVE, SHA256, URL
from .common import git_head

MANIFEST = Path("sources.json")
SOURCES = Path("scripts/navigation")


def prepare() -> Path:
    commit = git_head()
    stage = Path(tempfile.mkdtemp(prefix="navigation-"))
    files = subprocess.check_output(
        ["git", "ls-tree", "--name-only", "-r", commit, "--", str(SOURCES)], text=True,
    ).splitlines()
    hashes = {}
    for name in sorted(files):
        if not name.endswith(".py") or Path(name).parent != SOURCES:
            continue
        content = subprocess.check_output(["git", "show", f"{commit}:phase1_pilot/{name}"])
        dest = stage / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    if str(SOURCES / "bundle.py") not in hashes:
        raise RuntimeError("Run from phase1_pilot at the registered code commit")
    (stage / MANIFEST).write_text(json.dumps({"commit": commit, "sha256": hashes}))
    return stage


def fetch() -> None:
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        with urlopen(URL, timeout=40) as response:
            payload = response.read(16_000_000)
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError("Unexpected archive contents")
        ARCHIVE.write_bytes(payload)
    Path("results").mkdir(exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fetch"])
    if parser.parse_args().action == "prepare":
        print(prepare())
    else:
        fetch()
