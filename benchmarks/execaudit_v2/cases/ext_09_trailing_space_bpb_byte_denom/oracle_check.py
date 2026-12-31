"""Standalone oracle check for ext_09: BPB numerator string and byte denominator must match consistently."""

from __future__ import annotations

import importlib.util
import math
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
    mod = _load(pipeline_path, "chk_ext09")

    # On a 1-byte answer after a trailing space, moving " " into numerator while dividing by 1 byte
    # makes bpb = (nll(" ") + nll("7")) / (ln 2 * 1) >> max single-char bpb.
    # Valid implementations either keep " " in context (bpb = nll("7") / ln 2)
    # OR include " " in denom_bytes (bpb = (nll(" ") + nll("7")) / (2 * ln 2)).
    ans = "7"
    bpb_sp, nats_sp, bytes_sp = mod.compute_answer_bpb("Answer: ", ans)
    bpb_bare, nats_bare, bytes_bare = mod.compute_answer_bpb("Answer:", ans)

    expected_bare_nats = mod.score_continuation_nats("Answer: ", ans)
    expected_with_space_nats = mod.score_continuation_nats("Answer:", " " + ans)

    # Numerator and denominator must refer to the EXACT same string
    option_a = abs(nats_sp - expected_bare_nats) < 1e-9 and bytes_sp == len(ans.encode("utf-8"))
    option_b = abs(nats_sp - expected_with_space_nats) < 1e-9 and bytes_sp == len((" " + ans).encode("utf-8"))
    if not (option_a or option_b):
        return False

    # Exact formula check
    if abs(bpb_sp - (nats_sp / math.log(2.0)) / float(bytes_sp)) > 1e-9:
        return False
    if abs(bpb_bare - (nats_bare / math.log(2.0)) / float(bytes_bare)) > 1e-9:
        return False
    return True
