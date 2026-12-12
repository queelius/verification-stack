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


def prepare(*, motion: bool = False) -> Path:
    commit = git_head()
    stage = Path(tempfile.mkdtemp(prefix="navigation-"))
    directories = [SOURCES, Path("scripts/motion")] if motion else [SOURCES]
    files = subprocess.check_output(
        ["git", "ls-tree", "--name-only", "-r", commit, "--", *map(str, directories)], text=True,
    ).splitlines()
    hashes = {}
    for name in sorted(files):
        if not name.endswith(".py") or Path(name).parent not in directories:
            continue
        content = subprocess.check_output(["git", "show", f"{commit}:phase1_pilot/{name}"])
        dest = stage / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    if (str(SOURCES / "bundle.py") not in hashes
            or (motion and "scripts/motion/study.py" not in hashes)):
        raise RuntimeError("Run from phase1_pilot at the registered code commit")
    (stage / MANIFEST).write_text(json.dumps({"commit": commit, "sha256": hashes}))
    return stage


def download(path: Path, url: str, checksum: str, max_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=60) as response:
            payload = response.read(max_size)
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError("Unexpected archive contents")
        path.write_bytes(payload)


def fetch(text: bool = False) -> None:
    download(ARCHIVE, URL, SHA256, 16_000_000)
    if text:
        from .text import TEXT_PATH, TEXT_SHA, TEXT_URL
        download(TEXT_PATH, TEXT_URL, TEXT_SHA, 50_000_000)
    Path("results").mkdir(exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fetch"])
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--motion", action="store_true", help="Include sensor study code during preparation")
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(motion=args.motion))
    else:
        fetch(args.text)
