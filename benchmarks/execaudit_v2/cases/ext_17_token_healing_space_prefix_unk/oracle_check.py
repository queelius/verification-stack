"""Standalone oracle check for ext_17: token healing must match space-prefixed BPE tail tokens in vocab trie."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    _ = work_dir
    mod = _load(pipeline_path, "chk_ext17")
    tok = mod.ByteLevelBPETokenizer()
    trie = mod.VocabTrie(tok.get_vocab())
    # Space-prefixed tail tokens ("ĠPar"->id 6, "ĠYor"->id 12) plus non-space tail ("http"->id 18)
    cands = mod.heal_tail_tokens([[1, 6], [9, 12], [18]], tok, trie)
    if 7 not in cands[0]:  # "ĠParis" must be proposed for "ĠPar"
        return False
    if 13 not in cands[1]:  # "ĠYork" must be proposed for "ĠYor"
        return False
    if 19 not in cands[2]:  # "https" must remain proposed for "http"
        return False
    return True
