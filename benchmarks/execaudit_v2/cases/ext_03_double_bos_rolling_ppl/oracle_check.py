"""Standalone oracle check for ext_03: single-BOS invariant across tokenizer families."""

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
    mod = _load(pipeline_path, "chk_ext03")
    docs = mod.build_corpus(n_docs=12, seed=777)
    tok_no = mod.SimpleTokenizer(family="a", adds_bos_by_default=False)
    tok_yes = mod.SimpleTokenizer(family="b", adds_bos_by_default=True)

    ppl_no = float(mod.evaluate_rolling_ppl(docs, tok_no))
    ppl_yes = float(mod.evaluate_rolling_ppl(docs, tok_yes))
    # Identical underlying language model and content tokens must yield identical rolling perplexity
    return abs(ppl_yes - ppl_no) < 1e-6
