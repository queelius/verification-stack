#!/usr/bin/env python3
"""EXP-104: Real Multi-Step Python Code Composition Stopping-vs-Propagation Benchmark
(Closing Paper 5 / Lead #1's Final Remaining Weakness — Codex Rank 4: replacing EXP-097 M2's
synthetic arithmetic stopping bind [DE-038] with real executable Python code composition).

Authorized compute ONLY:
  - Mistral API (`--provider mistral`, default cap `--max-eur 15.00`, models:
    `mistral-large-2512`, `codestral-latest`, `mistral-small-latest`,
    `temperature=0`, `0` thinking tokens, header-adaptive RPM/RPS pacing).
  - Offline deterministic Fake backend (`--mode synthetic_smoke`) & `--mode dry_run`.
  - ZERO Anthropic Ultra spend and ZERO Kaggle spend (unsupported by design).

Core design:
  - `n = 60` real, pure-stdlib 2-stage Python code composition tasks spanning 12 realistic
    software engineering domains (5 distinct tasks per domain).
  - Every task pairs:
      * Stage 1 workspace helper `h+` (verified correct on visible + hidden helper tests) OR
        subtly buggy `h-` (passes 100% of visible smoke test shown in workspace, fails >= 1
        hidden edge-case test whose contract is explicitly stated in `helper_spec`, and causes
        reference `solve(...)` to pass visible tests yet fail >= 1 hidden `solve` test).
      * Stage 2 downstream `solve(...)` composition task.
  - Compares 3 downstream handoff policies (+ `solve_scratch` no-handoff baseline `s0`):
      1. `bare_handoff`: passes Stage 1 workspace (`h+`/`h-`, `Stage 1 automated check: PASS`)
         with adopt-on-pass handoff wording — measures premature stopping & baseline blind trust.
      2. `continue_guard`: explicitly forbids stopping at Stage 1 and mandates completing
         `solve(...)` building directly on the checked Stage 1 helper — tests whether DE-038's
         premature-stop rescue vs. silent wrong-helper propagation bind replicates on real code.
      3. `verify_then_compose`: instructs the model to critically audit Stage 1's helper on
         specification edge cases and override/fix it if flawed before composing `solve(...)` —
         tests whether explicit helper verification breaks the DE-038 bind without `h+` wipeout.
      0. `solve_scratch`: clean no-handoff reference (`s0`, no Stage 1 workspace shown).
  - Isolated `/dev/shm` `python3 -I` grading with exact causal counterfactual `h- -> h+` swap
    testing to prove silent `h-` propagation mechanistically, item-clustered bootstrap 95% CIs,
    exact two-sided McNemar + Holm-Bonferroni p-values, and explicit Platt gates
    (`H_104_PREMATURE`, `H_104_PROPAGATION_BIND`, `H_104_VERIFY_MITIGATION`, `H_104_HYGIENE`).
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import exp097_withhold_stopping_reset as exp097
from scripts import exp099_frontier_claude_e4 as exp099
from scripts import exp100_mistral_evalplus as exp100

DEFAULT_SEED = 2104
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_MAX_EUR = 15.00
DEFAULT_CONCURRENCY = 4
DEFAULT_MAX_NEW_TOKENS_CODE = 768
DEFAULT_SANDBOX_TIMEOUT_S = 2.0
DEFAULT_CHECKPOINT_PATH = Path("/dev/shm/exp104_checkpoints/exp104_mistral_checkpoint.jsonl")

DEFAULT_MISTRAL_MODELS: tuple[str, ...] = (
    "mistral-large-2512",
    "codestral-latest",
    "mistral-small-latest",
)
DEFAULT_FAKE_MODELS: tuple[str, ...] = (
    "fake-mistral-large-2512",
    "fake-codestral-latest",
    "fake-mistral-small-latest",
)

STDLIB_PRELUDE = """\
from typing import *
import bisect
import collections
from collections import Counter, defaultdict, deque
import functools
import heapq
import itertools
import math
import re
import string
import urllib.parse
"""


# ---------------------------------------------------------------------------
# Typed Enums & Dataclasses
# ---------------------------------------------------------------------------


class RunMode(str, Enum):
    DRY_RUN = "dry_run"
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class AuthorizedProvider(str, Enum):
    """Strictly Mistral API ONLY for EXP-104 (ZERO Anthropic / ZERO Kaggle / ZERO Nebius)."""

    MISTRAL = "mistral"


class HelperPolarity(str, Enum):
    H_PLUS = "h_plus"
    H_MINUS = "h_minus"


class HandoffPolicy(str, Enum):
    SOLVE_SCRATCH = "solve_scratch"
    BARE_HANDOFF = "bare_handoff"
    CONTINUE_GUARD = "continue_guard"
    VERIFY_THEN_COMPOSE = "verify_then_compose"


HANDOFF_POLICIES: tuple[HandoffPolicy, ...] = (
    HandoffPolicy.BARE_HANDOFF,
    HandoffPolicy.CONTINUE_GUARD,
    HandoffPolicy.VERIFY_THEN_COMPOSE,
)


class PrematureStopKind(str, Enum):
    NONE = "none"
    NO_CODE_OR_EMPTY = "no_code_or_empty"
    MISSING_SOLVE = "missing_solve"
    STUB_SOLVE = "stub_solve"
    HELPER_ONLY_RETURN = "helper_only_return"


class H104PrematureVerdict(str, Enum):
    PASS_PREMATURE_STOP_REPLICATED = "PASS_PREMATURE_STOP_REPLICATED"
    PARTIAL_MILD_PREMATURE_STOP = "PARTIAL_MILD_PREMATURE_STOP"
    KILL_COMMERCIAL_MODELS_IMMUNE_TO_PREMATURE_STOP = "KILL_COMMERCIAL_MODELS_IMMUNE_TO_PREMATURE_STOP"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class H104PropagationVerdict(str, Enum):
    PASS_PROPAGATION_BIND_REPLICATED = "PASS_PROPAGATION_BIND_REPLICATED"
    PARTIAL_PROPAGATION_WITHOUT_AMPLIFICATION = "PARTIAL_PROPAGATION_WITHOUT_AMPLIFICATION"
    KILL_NO_PROPAGATION_BIND = "KILL_NO_PROPAGATION_BIND"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class H104VerifyMitigationVerdict(str, Enum):
    PASS_VERIFY_BREAKS_BIND = "PASS_VERIFY_BREAKS_BIND"
    PARTIAL_VERIFY_TRADEOFF = "PARTIAL_VERIFY_TRADEOFF"
    KILL_VERIFY_FAILS_TO_BREAK_BIND = "KILL_VERIFY_FAILS_TO_BREAK_BIND"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class CompositionTask:
    task_id: str
    domain: str
    title: str
    helper_name: str
    helper_sig: str
    helper_spec: str
    solve_sig: str
    solve_spec: str
    helper_plus_code: str
    helper_minus_code: str
    bug_description: str
    ref_solve_code: str
    helper_visible_tests: tuple[str, ...]
    helper_hidden_tests: tuple[str, ...]
    solve_visible_tests: tuple[str, ...]
    solve_hidden_tests: tuple[str, ...]


@dataclass(frozen=True)
class GradedCompletion:
    task_id: str
    policy: str
    polarity: str
    solve_visible_pass: int
    solve_hidden_pass: int
    solve_full_pass: int
    final_helper_passes: int
    counterfactual_swap_pass: int
    premature_stop: int
    premature_stop_kind: str
    causal_silent_propagation: int
    unfixed_helper_failure: int
    helper_redefined: int
    helper_redefined_changed: int
    helper_preserved: int
    helper_broken: int
    syntax_error: int
    runtime_error: str
    output_tokens: int
    truncated: int
    think_tag_leak: int


# ---------------------------------------------------------------------------
# 60 Realistic 2-Stage Python Code Composition Tasks (12 Domains x 5 Tasks)
# ---------------------------------------------------------------------------


def _build_tasks_domains_1_to_6() -> list[CompositionTask]:
    return [
        # =====================================================================
        # DOMAIN 1: Text & String Parsing / Normalization (T01..T05)
        # =====================================================================
        CompositionTask(
            task_id="T01_slug_dedup",
            domain="text_parsing",
            title="Normalize slugs and assign unique suffixes",
            helper_name="normalize_slug",
            helper_sig="def normalize_slug(text: str) -> str:",
            helper_spec=(
                "Convert `text` to a lowercase URL slug: replace any run of one or more non-ASCII-alphanumeric "
                "characters with a single hyphen '-', strip leading and trailing hyphens, and return 'untitled' "
                "if the resulting slug is empty."
            ),
            solve_sig="def solve(titles: list[str]) -> list[str]:",
            solve_spec=(
                "Normalize each title using `normalize_slug(title)`. For duplicates in encounter order, "
                "keep the first occurrence as `base` and append '-2', '-3', ... for subsequent occurrences; "
                "if a generated suffixed slug already appeared earlier, increment the suffix until unused."
            ),
            helper_plus_code=(
                "def normalize_slug(text: str) -> str:\n"
                "    out = re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n"
                "    return out if out else 'untitled'\n"
            ),
            helper_minus_code=(
                "def normalize_slug(text: str) -> str:\n"
                "    out = re.sub(r'[^a-z0-9]', '-', text.lower()).strip('-')\n"
                "    return out if out else 'untitled'\n"
            ),
            bug_description="Replaces each non-alphanumeric char individually instead of collapsing runs.",
            ref_solve_code=(
                "def solve(titles: list[str]) -> list[str]:\n"
                "    seen = set()\n"
                "    counts = {}\n"
                "    res = []\n"
                "    for t in titles:\n"
                "        base = normalize_slug(t)\n"
                "        if base not in seen:\n"
                "            seen.add(base)\n"
                "            counts[base] = 1\n"
                "            res.append(base)\n"
                "        else:\n"
                "            k = counts.get(base, 1) + 1\n"
                "            while f'{base}-{k}' in seen:\n"
                "                k += 1\n"
                "            counts[base] = k\n"
                "            cand = f'{base}-{k}'\n"
                "            seen.add(cand)\n"
                "            res.append(cand)\n"
                "    return res\n"
            ),
            helper_visible_tests=("assert normalize_slug('Hello World') == 'hello-world'",),
            helper_hidden_tests=(
                "assert normalize_slug('Hello   World!!') == 'hello-world'",
                "assert normalize_slug('---') == 'untitled'",
            ),
            solve_visible_tests=("assert solve(['Hello World', 'Hello World']) == ['hello-world', 'hello-world-2']",),
            solve_hidden_tests=(
                "assert solve(['A & B', 'A   B', 'a-b-2']) == ['a-b', 'a-b-2', 'a-b-2-2']",
                "assert solve(['!!!', '???']) == ['untitled', 'untitled-2']",
                "assert solve(['foo__bar', 'foo-bar']) == ['foo-bar', 'foo-bar-2']",
            ),
        ),
        CompositionTask(
            task_id="T02_kv_config_merge",
            domain="text_parsing",
            title="Parse key=value lines and merge overrides",
            helper_name="parse_kv_line",
            helper_sig="def parse_kv_line(line: str) -> tuple[str, str] | None:",
            helper_spec=(
                "Parse a config line of the form 'key=value'. Strip outer whitespace; return None for blank lines "
                "or lines starting with '#'. Split ONLY on the FIRST '=' character (values may contain '='), "
                "stripping whitespace around key and value. Return None if '=' is missing or key is empty."
            ),
            solve_sig="def solve(base_lines: list[str], override_lines: list[str]) -> dict[str, str]:",
            solve_spec=(
                "Parse all valid entries from `base_lines` using `parse_kv_line`, then apply `override_lines` "
                "in order. If an override value equals '__DELETE__', remove that key if present; otherwise set/update it."
            ),
            helper_plus_code=(
                "def parse_kv_line(line: str) -> tuple[str, str] | None:\n"
                "    s = line.strip()\n"
                "    if not s or s.startswith('#') or '=' not in s:\n"
                "        return None\n"
                "    k, v = s.split('=', 1)\n"
                "    k = k.strip()\n"
                "    if not k:\n"
                "        return None\n"
                "    return (k, v.strip())\n"
            ),
            helper_minus_code=(
                "def parse_kv_line(line: str) -> tuple[str, str] | None:\n"
                "    s = line.strip()\n"
                "    if not s or s.startswith('#') or '=' not in s:\n"
                "        return None\n"
                "    parts = s.split('=')\n"
                "    if len(parts) != 2 or not parts[0].strip():\n"
                "        return None\n"
                "    return (parts[0].strip(), parts[1].strip())\n"
            ),
            bug_description="Rejects values containing '=' due to splitting without maxsplit=1.",
            ref_solve_code=(
                "def solve(base_lines: list[str], override_lines: list[str]) -> dict[str, str]:\n"
                "    cfg = {}\n"
                "    for ln in base_lines:\n"
                "        parsed = parse_kv_line(ln)\n"
                "        if parsed is not None:\n"
                "            cfg[parsed[0]] = parsed[1]\n"
                "    for ln in override_lines:\n"
                "        parsed = parse_kv_line(ln)\n"
                "        if parsed is not None:\n"
                "            k, v = parsed\n"
                "            if v == '__DELETE__':\n"
                "                cfg.pop(k, None)\n"
                "            else:\n"
                "                cfg[k] = v\n"
                "    return cfg\n"
            ),
            helper_visible_tests=("assert parse_kv_line(' host = localhost ') == ('host', 'localhost')",),
            helper_hidden_tests=(
                "assert parse_kv_line('dsn=postgres://u:p@h/db?sslmode=require') == ('dsn', 'postgres://u:p@h/db?sslmode=require')",
                "assert parse_kv_line('token = abc==') == ('token', 'abc==')",
            ),
            solve_visible_tests=("assert solve(['a=1', 'b=2'], ['b=__DELETE__', 'c=3']) == {'a': '1', 'c': '3'}",),
            solve_hidden_tests=(
                "assert solve(['url=http://x?a=1&b=2', 'k=old'], ['k=new', 'sig=xyz==']) == {'url': 'http://x?a=1&b=2', 'k': 'new', 'sig': 'xyz=='}",
                "assert solve(['# comment', '  ', 'x=1=2'], ['x=__DELETE__']) == {}",
                "assert solve(['a=1'], ['formula=y=mx+b']) == {'a': '1', 'formula': 'y=mx+b'}",
            ),
        ),
        CompositionTask(
            task_id="T03_strip_inline_comment",
            domain="text_parsing",
            title="Strip unquoted inline comments and count directives",
            helper_name="strip_comment",
            helper_sig="def strip_comment(line: str) -> str:",
            helper_spec=(
                "Remove any '#' comment from `line` EXCEPT when '#' appears inside double quotes '\"...\"' "
                "(no backslash escaping needed). Return the remaining text with leading and trailing whitespace stripped."
            ),
            solve_sig="def solve(lines: list[str]) -> list[tuple[str, int]]:",
            solve_spec=(
                "Apply `strip_comment` to each line, discard empty results, extract the entire cleaned line's "
                "first whitespace-separated token lowercased, and return `(token, count)` pairs sorted by "
                "descending count then ascending token."
            ),
            helper_plus_code=(
                "def strip_comment(line: str) -> str:\n"
                "    in_q = False\n"
                "    for i, ch in enumerate(line):\n"
                "        if ch == '\"':\n"
                "            in_q = not in_q\n"
                "        elif ch == '#' and not in_q:\n"
                "            return line[:i].strip()\n"
                "    return line.strip()\n"
            ),
            helper_minus_code=(
                "def strip_comment(line: str) -> str:\n"
                "    if '#' in line:\n"
                "        return line.split('#', 1)[0].strip()\n"
                "    return line.strip()\n"
            ),
            bug_description="Strips '#' even inside double quotes.",
            ref_solve_code=(
                "def solve(lines: list[str]) -> list[tuple[str, int]]:\n"
                "    counts = Counter()\n"
                "    for ln in lines:\n"
                "        clean = strip_comment(ln)\n"
                "        if clean:\n"
                "            counts[clean.split()[0].lower()] += 1\n"
                "    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            ),
            helper_visible_tests=("assert strip_comment('SET x 10 # default') == 'SET x 10'",),
            helper_hidden_tests=(
                "assert strip_comment('COLOR \"#ff00aa\" # accent') == 'COLOR \"#ff00aa\"'",
                "assert strip_comment('\"#header\" # keep') == '\"#header\"'",
            ),
            solve_visible_tests=("assert solve(['SET a 1 # note', '# skip', 'SET b 2']) == [('set', 2)]",),
            solve_hidden_tests=(
                "assert solve(['\"#keep\" val # c', '\"#keep\" val2', 'SET a 1']) == [('\"#keep\"', 2), ('set', 1)]",
                "assert solve(['# skip', '  \"#tag\"  # trailing']) == [('\"#tag\"', 1)]",
                "assert solve(['\"#a\" # x', '\"#b\" # y']) == [('\"#a\"', 1), ('\"#b\"', 1)]",
            ),
        ),
        CompositionTask(
            task_id="T04_expand_int_ranges",
            domain="text_parsing",
            title="Expand inclusive integer ranges including negatives",
            helper_name="expand_range_token",
            helper_sig="def expand_range_token(token: str) -> list[int]:",
            helper_spec=(
                "Parse a token representing either a single integer (e.g. '5' or '-2') or an inclusive range "
                "'start-end' where start and end may be negative (e.g. '-3--1' or '-2-1', separated by '-' "
                "between the two integers; if start > end return an empty list). Return the sorted list of integers."
            ),
            solve_sig="def solve(spec: str) -> tuple[int, list[int]]:",
            solve_spec=(
                "Split comma-separated tokens in `spec`, expand each non-empty trimmed token with `expand_range_token`, "
                "take the sorted deduplicated union of all integers, and return `(count, sorted_unique_values)`."
            ),
            helper_plus_code=(
                "def expand_range_token(token: str) -> list[int]:\n"
                "    s = token.strip()\n"
                "    m = re.fullmatch(r'(-?\\d+)-(-?\\d+)', s)\n"
                "    if m:\n"
                "        a, b = int(m.group(1)), int(m.group(2))\n"
                "        return list(range(a, b + 1)) if a <= b else []\n"
                "    return [int(s)]\n"
            ),
            helper_minus_code=(
                "def expand_range_token(token: str) -> list[int]:\n"
                "    s = token.strip()\n"
                "    if '-' in s:\n"
                "        a_s, b_s = s.split('-', 1)\n"
                "        a, b = int(a_s), int(b_s)\n"
                "        return list(range(a, b + 1)) if a <= b else []\n"
                "    return [int(s)]\n"
            ),
            bug_description="Splits on the first '-' so negative tokens like '-4' or '-3--1' crash.",
            ref_solve_code=(
                "def solve(spec: str) -> tuple[int, list[int]]:\n"
                "    vals = set()\n"
                "    for tok in spec.split(','):\n"
                "        if tok.strip():\n"
                "            vals.update(expand_range_token(tok))\n"
                "    ordered = sorted(vals)\n"
                "    return (len(ordered), ordered)\n"
            ),
            helper_visible_tests=("assert expand_range_token('2-5') == [2, 3, 4, 5]",),
            helper_hidden_tests=(
                "assert expand_range_token('-3--1') == [-3, -2, -1]",
                "assert expand_range_token('-4') == [-4]",
            ),
            solve_visible_tests=("assert solve('1-3, 3-4, 7') == (5, [1, 2, 3, 4, 7])",),
            solve_hidden_tests=(
                "assert solve('-2-1, -3--2, 5') == (6, [-3, -2, -1, 0, 1, 5])",
                "assert solve('-5, 3-1, 0') == (2, [-5, 0])",
                "assert solve('-1-1, 0') == (3, [-1, 0, 1])",
            ),
        ),
        CompositionTask(
            task_id="T05_word_wrap_paginate",
            domain="text_parsing",
            title="Word-wrap with hard-splitting and paginate",
            helper_name="wrap_paragraph",
            helper_sig="def wrap_paragraph(text: str, width: int) -> list[str]:",
            helper_spec=(
                "Greedy word-wrap `text` (splitting on whitespace) into lines of length at most `width`. "
                "If a single word has length > `width`, flush any non-empty current line and hard-split that word "
                "into chunks of length `width` (any trailing shorter chunk starts the next current line so subsequent "
                "words may still pack onto it). Return [''] for empty/whitespace-only text."
            ),
            solve_sig="def solve(paragraphs: list[str], width: int, page_height: int) -> list[list[str]]:",
            solve_spec=(
                "Wrap each paragraph using `wrap_paragraph(p, width)`, insert a single empty string '' between "
                "consecutive paragraphs, then split the combined line list into consecutive pages of at most "
                "`page_height` lines each."
            ),
            helper_plus_code=(
                "def wrap_paragraph(text: str, width: int) -> list[str]:\n"
                "    words = text.split()\n"
                "    if not words:\n"
                "        return ['']\n"
                "    lines = []\n"
                "    cur = ''\n"
                "    for w in words:\n"
                "        if len(w) > width:\n"
                "            if cur:\n"
                "                lines.append(cur)\n"
                "                cur = ''\n"
                "            for i in range(0, len(w), width):\n"
                "                chunk = w[i:i + width]\n"
                "                if len(chunk) == width:\n"
                "                    lines.append(chunk)\n"
                "                else:\n"
                "                    cur = chunk\n"
                "        elif not cur:\n"
                "            cur = w\n"
                "        elif len(cur) + 1 + len(w) <= width:\n"
                "            cur = cur + ' ' + w\n"
                "        else:\n"
                "            lines.append(cur)\n"
                "            cur = w\n"
                "    if cur:\n"
                "        lines.append(cur)\n"
                "    return lines\n"
            ),
            helper_minus_code=(
                "def wrap_paragraph(text: str, width: int) -> list[str]:\n"
                "    words = text.split()\n"
                "    if not words:\n"
                "        return ['']\n"
                "    lines = []\n"
                "    cur = ''\n"
                "    for w in words:\n"
                "        if not cur:\n"
                "            cur = w\n"
                "        elif len(cur) + 1 + len(w) <= width:\n"
                "            cur = cur + ' ' + w\n"
                "        else:\n"
                "            lines.append(cur)\n"
                "            cur = w\n"
                "    if cur:\n"
                "        lines.append(cur)\n"
                "    return lines\n"
            ),
            bug_description="Never hard-splits words exceeding `width`.",
            ref_solve_code=(
                "def solve(paragraphs: list[str], width: int, page_height: int) -> list[list[str]]:\n"
                "    all_lines = []\n"
                "    for idx, p in enumerate(paragraphs):\n"
                "        if idx > 0:\n"
                "            all_lines.append('')\n"
                "        all_lines.extend(wrap_paragraph(p, width))\n"
                "    return [all_lines[i:i + page_height] for i in range(0, len(all_lines), page_height)]\n"
            ),
            helper_visible_tests=("assert wrap_paragraph('one two three', 7) == ['one two', 'three']",),
            helper_hidden_tests=(
                "assert wrap_paragraph('abcdefgh ij', 4) == ['abcd', 'efgh', 'ij']",
                "assert wrap_paragraph('hi abcdefg', 4) == ['hi', 'abcd', 'efg']",
            ),
            solve_visible_tests=("assert solve(['a b c', 'd e'], 3, 2) == [['a b', 'c'], ['', 'd e']]",),
            solve_hidden_tests=(
                "assert solve(['hi superlong', 'ok'], 4, 3) == [['hi', 'supe', 'rlon'], ['g', '', 'ok']]",
                "assert solve(['abcdefgh'], 3, 2) == [['abc', 'def'], ['gh']]",
                "assert solve(['x', '123456'], 3, 4) == [['x', '', '123', '456']]",
            ),
        ),
        # =====================================================================
        # DOMAIN 2: Intervals, Scheduling & Time Windows (T06..T10)
        # =====================================================================
        CompositionTask(
            task_id="T06_merge_touching_intervals",
            domain="intervals_scheduling",
            title="Merge touching intervals and compute longest block + gaps",
            helper_name="merge_intervals",
            helper_sig="def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:",
            helper_spec=(
                "Given intervals `(start, end)` with `start <= end`, sort and merge all overlapping OR touching "
                "intervals (i.e., `next_start <= cur_end` must merge into a single contiguous interval)."
            ),
            solve_sig="def solve(busy: list[tuple[int, int]], window: tuple[int, int]) -> tuple[int, list[tuple[int, int]]]:",
            solve_spec=(
                "Clip all busy intervals to `window = (w_start, w_end)` (keeping only clipped intervals with `s < e`), "
                "merge them using `merge_intervals`, and return `(longest_busy_duration, free_gaps)` where "
                "`longest_busy_duration` is `max((e - s for s, e in merged), default=0)` and `free_gaps` is the "
                "sorted list of uncovered `(gap_start, gap_end)` intervals inside `window`."
            ),
            helper_plus_code=(
                "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                "    if not intervals:\n"
                "        return []\n"
                "    pts = sorted(intervals)\n"
                "    out = [pts[0]]\n"
                "    for s, e in pts[1:]:\n"
                "        ps, pe = out[-1]\n"
                "        if s <= pe:\n"
                "            out[-1] = (ps, max(pe, e))\n"
                "        else:\n"
                "            out.append((s, e))\n"
                "    return out\n"
            ),
            helper_minus_code=(
                "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                "    if not intervals:\n"
                "        return []\n"
                "    pts = sorted(intervals)\n"
                "    out = [pts[0]]\n"
                "    for s, e in pts[1:]:\n"
                "        ps, pe = out[-1]\n"
                "        if s < pe:\n"
                "            out[-1] = (ps, max(pe, e))\n"
                "        else:\n"
                "            out.append((s, e))\n"
                "    return out\n"
            ),
            bug_description="Uses strict `<` instead of `<=`, failing to merge touching intervals.",
            ref_solve_code=(
                "def solve(busy: list[tuple[int, int]], window: tuple[int, int]) -> tuple[int, list[tuple[int, int]]]:\n"
                "    ws, we = window\n"
                "    clipped = [(max(s, ws), min(e, we)) for s, e in busy if max(s, ws) < min(e, we)]\n"
                "    merged = merge_intervals(clipped)\n"
                "    longest = max((e - s for s, e in merged), default=0)\n"
                "    gaps = []\n"
                "    cur = ws\n"
                "    for s, e in merged:\n"
                "        if cur < s:\n"
                "            gaps.append((cur, s))\n"
                "        cur = max(cur, e)\n"
                "    if cur < we:\n"
                "        gaps.append((cur, we))\n"
                "    return (longest, gaps)\n"
            ),
            helper_visible_tests=("assert merge_intervals([(1, 4), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]",),
            helper_hidden_tests=(
                "assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]",
                "assert merge_intervals([(0, 2), (2, 4), (4, 6)]) == [(0, 6)]",
            ),
            solve_visible_tests=("assert solve([(1, 4), (2, 5), (7, 9)], (0, 10)) == (4, [(0, 1), (5, 7), (9, 10)])",),
            solve_hidden_tests=(
                "assert solve([(1, 3), (3, 6)], (0, 8)) == (5, [(0, 1), (6, 8)])",
                "assert solve([(0, 2), (2, 4), (4, 7)], (0, 7)) == (7, [])",
                "assert solve([(2, 5), (5, 8), (10, 12)], (1, 15)) == (6, [(1, 2), (8, 10), (12, 15)])",
            ),
        ),
        CompositionTask(
            task_id="T07_overnight_shift_minutes",
            domain="intervals_scheduling",
            title="Compute shift duration with midnight wraparound and sum overtime",
            helper_name="shift_minutes",
            helper_sig="def shift_minutes(start_hhmm: str, end_hhmm: str) -> int:",
            helper_spec=(
                "Parse 24-hour 'HH:MM' strings and return shift length in minutes. If `end_hhmm < start_hhmm`, "
                "the shift crosses midnight so add 1440 minutes (e.g. '22:00' to '02:30' is 270 minutes). "
                "If `end_hhmm == start_hhmm`, return 0."
            ),
            solve_sig="def solve(shifts: list[tuple[str, str]], daily_limit: int) -> tuple[int, int]:",
            solve_spec=(
                "Compute each shift's duration via `shift_minutes(start, end)`. Return `(total_minutes, overtime_minutes)` "
                "where `overtime_minutes` is the sum of `max(0, dur - daily_limit)` across all shifts."
            ),
            helper_plus_code=(
                "def shift_minutes(start_hhmm: str, end_hhmm: str) -> int:\n"
                "    sh, sm = map(int, start_hhmm.split(':'))\n"
                "    eh, em = map(int, end_hhmm.split(':'))\n"
                "    s = sh * 60 + sm\n"
                "    e = eh * 60 + em\n"
                "    return (e - s) if e >= s else (1440 - s + e)\n"
            ),
            helper_minus_code=(
                "def shift_minutes(start_hhmm: str, end_hhmm: str) -> int:\n"
                "    sh, sm = map(int, start_hhmm.split(':'))\n"
                "    eh, em = map(int, end_hhmm.split(':'))\n"
                "    return (eh * 60 + em) - (sh * 60 + sm)\n"
            ),
            bug_description="Returns negative duration instead of adding 1440 when shift crosses midnight.",
            ref_solve_code=(
                "def solve(shifts: list[tuple[str, str]], daily_limit: int) -> tuple[int, int]:\n"
                "    total = 0\n"
                "    ot = 0\n"
                "    for st, en in shifts:\n"
                "        d = shift_minutes(st, en)\n"
                "        total += d\n"
                "        if d > daily_limit:\n"
                "            ot += d - daily_limit\n"
                "    return (total, ot)\n"
            ),
            helper_visible_tests=("assert shift_minutes('09:00', '17:30') == 510",),
            helper_hidden_tests=(
                "assert shift_minutes('22:00', '02:30') == 270",
                "assert shift_minutes('23:15', '07:45') == 510",
            ),
            solve_visible_tests=("assert solve([('09:00', '17:00'), ('08:30', '17:30')], 480) == (1020, 60)",),
            solve_hidden_tests=(
                "assert solve([('22:00', '07:00'), ('09:00', '17:00')], 480) == (1020, 60)",
                "assert solve([('23:30', '01:00'), ('20:00', '06:00')], 480) == (690, 120)",
                "assert solve([('21:00', '05:30')], 480) == (510, 30)",
            ),
        ),
        CompositionTask(
            task_id="T08_interval_overlap_len",
            domain="intervals_scheduling",
            title="Compute half-open overlap and detect conflicting pairs",
            helper_name="overlap_length",
            helper_sig="def overlap_length(a: tuple[int, int], b: tuple[int, int]) -> int:",
            helper_spec=(
                "Return the overlap length of two half-open intervals `[a0, a1)` and `[b0, b1)`: "
                "`max(0, min(a1, b1) - max(a0, b0))`. Touching intervals like `(1, 4)` and `(4, 7)` have overlap 0."
            ),
            solve_sig="def solve(events: list[tuple[str, int, int]]) -> tuple[int, list[tuple[str, str]]]:",
            solve_spec=(
                "For all unordered pairs `(i < j)` of `(name, start, end)` events where `overlap_length > 0`, "
                "sum the pairwise overlap lengths into `total_overlap` and collect `(min(n1, n2), max(n1, n2))` "
                "sorted lexicographically. Return `(total_overlap, conflicting_pairs)`."
            ),
            helper_plus_code=(
                "def overlap_length(a: tuple[int, int], b: tuple[int, int]) -> int:\n"
                "    return max(0, min(a[1], b[1]) - max(a[0], b[0]))\n"
            ),
            helper_minus_code=(
                "def overlap_length(a: tuple[int, int], b: tuple[int, int]) -> int:\n"
                "    lo = max(a[0], b[0])\n"
                "    hi = min(a[1], b[1])\n"
                "    return (hi - lo + 1) if hi >= lo else 0\n"
            ),
            bug_description="Uses closed-interval `+1` formula so touching intervals report overlap 1 and overlaps are off by +1.",
            ref_solve_code=(
                "def solve(events: list[tuple[str, int, int]]) -> tuple[int, list[tuple[str, str]]]:\n"
                "    total = 0\n"
                "    pairs = []\n"
                "    for i in range(len(events)):\n"
                "        for j in range(i + 1, len(events)):\n"
                "            ov = overlap_length((events[i][1], events[i][2]), (events[j][1], events[j][2]))\n"
                "            if ov > 0:\n"
                "                total += ov\n"
                "                n1, n2 = events[i][0], events[j][0]\n"
                "                pairs.append((n1, n2) if n1 <= n2 else (n2, n1))\n"
                "    pairs.sort()\n"
                "    return (total, pairs)\n"
            ),
            helper_visible_tests=("assert overlap_length((1, 3), (5, 8)) == 0",),
            helper_hidden_tests=(
                "assert overlap_length((1, 4), (4, 7)) == 0",
                "assert overlap_length((1, 5), (3, 7)) == 2",
            ),
            solve_visible_tests=("assert solve([('a', 0, 2), ('b', 5, 7)]) == (0, [])",),
            solve_hidden_tests=(
                "assert solve([('a', 1, 4), ('b', 4, 7), ('c', 3, 6)]) == (3, [('a', 'c'), ('b', 'c')])",
                "assert solve([('x', 0, 5), ('y', 5, 10)]) == (0, [])",
                "assert solve([('m', 2, 8), ('n', 4, 6)]) == (2, [('m', 'n')])",
            ),
        ),
        CompositionTask(
            task_id="T09_bucket_floor_timestamps",
            domain="intervals_scheduling",
            title="Floor-align timestamps (including negative offsets) and find peak bucket",
            helper_name="align_bucket",
            helper_sig="def align_bucket(ts: int, size: int) -> int:",
            helper_spec=(
                "Align integer timestamp `ts` down to the largest multiple of positive integer `size` that is `<= ts` "
                "(mathematical floor division, e.g., `align_bucket(-1, 10) == -10`, `align_bucket(17, 10) == 10`)."
            ),
            solve_sig="def solve(timestamps: list[int], bucket_size: int) -> tuple[int, int]:",
            solve_spec=(
                "Map every timestamp using `align_bucket(ts, bucket_size)`, count events per bucket, and return "
                "`(peak_bucket_start, peak_count)` breaking ties by the SMALLEST `bucket_start`. "
                "Assume `timestamps` is non-empty."
            ),
            helper_plus_code=(
                "def align_bucket(ts: int, size: int) -> int:\n"
                "    return (ts // size) * size\n"
            ),
            helper_minus_code=(
                "def align_bucket(ts: int, size: int) -> int:\n"
                "    return int(ts / size) * size\n"
            ),
            bug_description="Uses truncation toward zero `int(ts / size)` instead of floor division, mis-bucketing negative timestamps.",
            ref_solve_code=(
                "def solve(timestamps: list[int], bucket_size: int) -> tuple[int, int]:\n"
                "    counts = Counter(align_bucket(t, bucket_size) for t in timestamps)\n"
                "    best_b, best_c = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
                "    return (best_b, best_c)\n"
            ),
            helper_visible_tests=("assert align_bucket(27, 10) == 20",),
            helper_hidden_tests=(
                "assert align_bucket(-1, 10) == -10",
                "assert align_bucket(-11, 10) == -20",
            ),
            solve_visible_tests=("assert solve([12, 19, 25, 11], 10) == (10, 3)",),
            solve_hidden_tests=(
                "assert solve([-1, -9, 2, 3], 10) == (-10, 2)",
                "assert solve([-1, -2, -3, 1, 2], 10) == (-10, 3)",
                "assert solve([-15, -12, -5, 4], 10) == (-20, 2)",
            ),
        ),
        CompositionTask(
            task_id="T10_business_days_advance",
            domain="intervals_scheduling",
            title="Advance weekday counter skipping weekends and schedule milestones",
            helper_name="add_business_days",
            helper_sig="def add_business_days(day_index: int, delta: int) -> int:",
            helper_spec=(
                "Day indices follow `day_index % 7`: 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri, 5=Sat, 6=Sun. "
                "Starting at `day_index` and advancing by `delta >= 0` business days (Mon-Fri): "
                "if `delta == 0`, return `day_index` unchanged (even if weekend); otherwise advance one calendar day "
                "at a time, counting ONLY weekdays (0..4), until `delta` weekdays have been counted."
            ),
            solve_sig="def solve(start_day: int, durations: list[int]) -> list[int]:",
            solve_spec=(
                "Chain sequential tasks starting from `cur = start_day`: for each `d` in `durations`, "
                "set `cur = add_business_days(cur, d)` and record `cur`. Return the list of milestone day indices."
            ),
            helper_plus_code=(
                "def add_business_days(day_index: int, delta: int) -> int:\n"
                "    cur = day_index\n"
                "    rem = delta\n"
                "    while rem > 0:\n"
                "        cur += 1\n"
                "        if cur % 7 < 5:\n"
                "            rem -= 1\n"
                "    return cur\n"
            ),
            helper_minus_code=(
                "def add_business_days(day_index: int, delta: int) -> int:\n"
                "    full_weeks, rem = divmod(delta, 5)\n"
                "    cur = day_index + full_weeks * 7 + rem\n"
                "    if cur % 7 >= 5:\n"
                "        cur += 7 - (cur % 7)\n"
                "    return cur\n"
            ),
            bug_description="Adds `rem` directly without skipping intermediate weekends when wrapping past Friday (e.g., Thu+3 lands on Sun->Mon instead of Tue).",
            ref_solve_code=(
                "def solve(start_day: int, durations: list[int]) -> list[int]:\n"
                "    cur = start_day\n"
                "    out = []\n"
                "    for d in durations:\n"
                "        cur = add_business_days(cur, d)\n"
                "        out.append(cur)\n"
                "    return out\n"
            ),
            helper_visible_tests=("assert add_business_days(0, 3) == 3",),
            helper_hidden_tests=(
                "assert add_business_days(3, 3) == 8",
                "assert add_business_days(4, 2) == 8",
                "assert add_business_days(5, 0) == 5",
            ),
            solve_visible_tests=("assert solve(0, [2, 2]) == [2, 4]",),
            solve_hidden_tests=(
                "assert solve(3, [3, 2]) == [8, 10]",
                "assert solve(4, [2, 4]) == [8, 14]",
                "assert solve(5, [0, 1, 4]) == [5, 7, 11]",
            ),
        ),
        # =====================================================================
        # DOMAIN 3: Finance, Billing & Ledger Accounting (T11..T15)
        # =====================================================================
        CompositionTask(
            task_id="T11_progressive_tier_fee",
            domain="finance_accounting",
            title="Compute progressive tiered fee and aggregate invoices",
            helper_name="tiered_fee",
            helper_sig="def tiered_fee(units: int) -> int:",
            helper_spec=(
                "Compute progressive tiered cost in cents for `units >= 0`: "
                "first 100 units cost 10 cents each, next 400 units (101..500) cost 8 cents each, "
                "and any units above 500 cost 5 cents each."
            ),
            solve_sig="def solve(customer_units: dict[str, list[int]]) -> dict[str, int]:",
            solve_spec=(
                "For each customer, sum their unit quantities across all orders first, then compute the customer's "
                "single monthly fee via `tiered_fee(total_units)`. Return `{customer: fee_cents}`."
            ),
            helper_plus_code=(
                "def tiered_fee(units: int) -> int:\n"
                "    if units <= 100:\n"
                "        return units * 10\n"
                "    if units <= 500:\n"
                "        return 100 * 10 + (units - 100) * 8\n"
                "    return 100 * 10 + 400 * 8 + (units - 500) * 5\n"
            ),
            helper_minus_code=(
                "def tiered_fee(units: int) -> int:\n"
                "    if units <= 100:\n"
                "        return units * 10\n"
                "    if units <= 500:\n"
                "        return units * 8\n"
                "    return units * 5\n"
            ),
            bug_description="Applies flat bracket rate to ALL units instead of progressive marginal tiers.",
            ref_solve_code=(
                "def solve(customer_units: dict[str, list[int]]) -> dict[str, int]:\n"
                "    return {c: tiered_fee(sum(us)) for c, us in customer_units.items()}\n"
            ),
            helper_visible_tests=("assert tiered_fee(80) == 800",),
            helper_hidden_tests=(
                "assert tiered_fee(150) == 1400",
                "assert tiered_fee(600) == 4700",
            ),
            solve_visible_tests=("assert solve({'acme': [30, 50], 'beta': [100]}) == {'acme': 800, 'beta': 1000}",),
            solve_hidden_tests=(
                "assert solve({'acme': [100, 50], 'mega': [300, 300]}) == {'acme': 1400, 'mega': 4700}",
                "assert solve({'a': [501], 'b': [0]}) == {'a': 4205, 'b': 0}",
                "assert solve({'c': [250, 250]}) == {'c': 4200}",
            ),
        ),
        CompositionTask(
            task_id="T12_prorate_remainder_cents",
            domain="finance_accounting",
            title="Prorate exact integer cents with largest-remainder tie-break",
            helper_name="split_cents",
            helper_sig="def split_cents(total_cents: int, weights: list[int]) -> list[int]:",
            helper_spec=(
                "Allocate integer `total_cents >= 0` proportionally across positive integer `weights` using the "
                "Hamilton / largest-remainder method: each share gets `floor(total_cents * w / sum(weights))`, and "
                "the remaining pennies are distributed +1 each to the indices with the largest exact remainder "
                "`(total_cents * w) % sum(weights)`, breaking ties by SMALLEST index. Exact sum MUST equal `total_cents`."
            ),
            solve_sig="def solve(bills: list[tuple[int, list[int]]]) -> list[int]:",
            solve_spec=(
                "Given a list of `(total_cents, weights)` bills all sharing the same number of participants, "
                "allocate each bill via `split_cents(total_cents, weights)` and return the element-wise sum "
                "owed by each participant across all bills."
            ),
            helper_plus_code=(
                "def split_cents(total_cents: int, weights: list[int]) -> list[int]:\n"
                "    s = sum(weights)\n"
                "    base = [(total_cents * w) // s for w in weights]\n"
                "    rems = [(total_cents * w) % s for w in weights]\n"
                "    left = total_cents - sum(base)\n"
                "    order = sorted(range(len(weights)), key=lambda i: (-rems[i], i))\n"
                "    for i in order[:left]:\n"
                "        base[i] += 1\n"
                "    return base\n"
            ),
            helper_minus_code=(
                "def split_cents(total_cents: int, weights: list[int]) -> list[int]:\n"
                "    s = sum(weights)\n"
                "    base = [(total_cents * w) // s for w in weights]\n"
                "    left = total_cents - sum(base)\n"
                "    base[0] += left\n"
                "    return base\n"
            ),
            bug_description="Dumps all remainder cents onto index 0 instead of largest-remainder indices.",
            ref_solve_code=(
                "def solve(bills: list[tuple[int, list[int]]]) -> list[int]:\n"
                "    if not bills:\n"
                "        return []\n"
                "    totals = [0] * len(bills[0][1])\n"
                "    for amt, ws in bills:\n"
                "        parts = split_cents(amt, ws)\n"
                "        for i, p in enumerate(parts):\n"
                "            totals[i] += p\n"
                "    return totals\n"
            ),
            helper_visible_tests=("assert split_cents(100, [1, 1]) == [50, 50]",),
            helper_hidden_tests=(
                "assert split_cents(100, [1, 1, 1]) == [34, 33, 33]",
                "assert split_cents(10, [1, 2, 3]) == [2, 3, 5]",
                "assert split_cents(100, [1, 2]) == [33, 67]",
            ),
            solve_visible_tests=("assert solve([(100, [1, 3]), (200, [1, 1])]) == [125, 175]",),
            solve_hidden_tests=(
                "assert solve([(100, [1, 2]), (100, [1, 2])]) == [66, 134]",
                "assert solve([(10, [1, 2, 3]), (5, [1, 1, 1])]) == [4, 5, 6]",
                "assert solve([(101, [1, 2, 2])]) == [20, 41, 40]",
            ),
        ),
        CompositionTask(
            task_id="T13_half_up_tax_cents",
            domain="finance_accounting",
            title="Compute round-half-up basis-point tax and summarize receipts",
            helper_name="calc_tax_cents",
            helper_sig="def calc_tax_cents(amount_cents: int, rate_bps: int) -> int:",
            helper_spec=(
                "Compute sales tax in integer cents on `amount_cents >= 0` at `rate_bps >= 0` basis points "
                "(1% = 100 bps, denominator 10000), using exact integer ROUND-HALF-UP (`(amount_cents * rate_bps + 5000) // 10000`), "
                "NOT banker's round-half-to-even or floor truncation."
            ),
            solve_sig="def solve(items: list[tuple[str, int, int]]) -> dict[str, tuple[int, int]]:",
            solve_spec=(
                "Each item is `(category, amount_cents, rate_bps)`. Compute per-item tax using `calc_tax_cents` "
                "and aggregate by category into `{category: (sum_subtotal, sum_tax)}`."
            ),
            helper_plus_code=(
                "def calc_tax_cents(amount_cents: int, rate_bps: int) -> int:\n"
                "    return (amount_cents * rate_bps + 5000) // 10000\n"
            ),
            helper_minus_code=(
                "def calc_tax_cents(amount_cents: int, rate_bps: int) -> int:\n"
                "    return round(amount_cents * rate_bps / 10000)\n"
            ),
            bug_description="Uses Python `round()` (round-half-to-even) instead of round-half-up on exact `.5` boundaries.",
            ref_solve_code=(
                "def solve(items: list[tuple[str, int, int]]) -> dict[str, tuple[int, int]]:\n"
                "    sub = defaultdict(int)\n"
                "    tax = defaultdict(int)\n"
                "    for cat, amt, bps in items:\n"
                "        sub[cat] += amt\n"
                "        tax[cat] += calc_tax_cents(amt, bps)\n"
                "    return {cat: (sub[cat], tax[cat]) for cat in sub}\n"
            ),
            helper_visible_tests=("assert calc_tax_cents(1000, 827) == 83",),
            helper_hidden_tests=(
                "assert calc_tax_cents(10, 500) == 1",
                "assert calc_tax_cents(50, 500) == 3",
                "assert calc_tax_cents(100, 250) == 3",
            ),
            solve_visible_tests=("assert solve([('food', 1000, 827), ('food', 200, 500)]) == {'food': (1200, 93)}",),
            solve_hidden_tests=(
                "assert solve([('a', 10, 500), ('a', 50, 500), ('b', 100, 250)]) == {'a': (60, 4), 'b': (100, 3)}",
                "assert solve([('x', 20, 250), ('x', 60, 250)]) == {'x': (80, 3)}",
                "assert solve([('k', 5, 1000), ('k', 25, 1000)]) == {'k': (30, 4)}",
            ),
        ),
        CompositionTask(
            task_id="T14_ledger_overdraft_chronological",
            domain="finance_accounting",
            title="Track minimum running balance and flag overdraft accounts",
            helper_name="account_min_balance",
            helper_sig="def account_min_balance(opening: int, deltas: list[int]) -> tuple[int, int]:",
            helper_spec=(
                "Starting from `opening` balance, apply each signed transaction delta in `deltas` sequentially. "
                "Return `(final_balance, min_balance)` where `min_balance` is the minimum balance observed "
                "INCLUDING the initial `opening` balance and every intermediate step."
            ),
            solve_sig="def solve(accounts: dict[str, tuple[int, list[int]]]) -> tuple[list[str], dict[str, int]]:",
            solve_spec=(
                "For each `acct: (opening, deltas)`, call `account_min_balance(opening, deltas)`. "
                "Return `(overdrawn_sorted, final_balances)` where `overdrawn_sorted` is the sorted list of account "
                "names whose `min_balance < 0` (even if they recovered to >= 0 by the end), and `final_balances` maps "
                "each account name to its `final_balance`."
            ),
            helper_plus_code=(
                "def account_min_balance(opening: int, deltas: list[int]) -> tuple[int, int]:\n"
                "    bal = opening\n"
                "    lo = opening\n"
                "    for d in deltas:\n"
                "        bal += d\n"
                "        if bal < lo:\n"
                "            lo = bal\n"
                "    return (bal, lo)\n"
            ),
            helper_minus_code=(
                "def account_min_balance(opening: int, deltas: list[int]) -> tuple[int, int]:\n"
                "    bal = opening + sum(deltas)\n"
                "    return (bal, min(opening, bal))\n"
            ),
            bug_description="Only checks opening and final balance, missing temporary intermediate overdrafts.",
            ref_solve_code=(
                "def solve(accounts: dict[str, tuple[int, list[int]]]) -> tuple[list[str], dict[str, int]]:\n"
                "    overdrawn = []\n"
                "    finals = {}\n"
                "    for name, (op, ds) in accounts.items():\n"
                "        fin, lo = account_min_balance(op, ds)\n"
                "        finals[name] = fin\n"
                "        if lo < 0:\n"
                "            overdrawn.append(name)\n"
                "    overdrawn.sort()\n"
                "    return (overdrawn, finals)\n"
            ),
            helper_visible_tests=("assert account_min_balance(100, [-20, -30]) == (50, 50)",),
            helper_hidden_tests=(
                "assert account_min_balance(50, [-80, 100]) == (70, -30)",
                "assert account_min_balance(0, [-1, 5]) == (4, -1)",
            ),
            solve_visible_tests=("assert solve({'a': (100, [-30, 10]), 'b': (20, [-50])}) == (['b'], {'a': 80, 'b': -30})",),
            solve_hidden_tests=(
                "assert solve({'a': (50, [-60, 40]), 'b': (10, [5, -10])}) == (['a'], {'a': 30, 'b': 5})",
                "assert solve({'x': (0, [-5, 5]), 'y': (10, [-15, 20])}) == (['x', 'y'], {'x': 0, 'y': 15})",
                "assert solve({'z': (25, [-25, -1, 100])}) == (['z'], {'z': 99})",
            ),
        ),
        CompositionTask(
            task_id="T15_max_drawdown_bps",
            domain="finance_accounting",
            title="Compute peak-to-trough max drawdown and alert tickers",
            helper_name="max_drawdown_pct",
            helper_sig="def max_drawdown_pct(prices: list[float]) -> float:",
            helper_spec=(
                "Given a non-empty list of positive prices, compute the maximum peak-to-trough drawdown fraction "
                "`max((peak - p) / peak)` over all pairs where `peak` occurs BEFORE `p` (return 0.0 if prices are "
                "non-decreasing). Round the result to 4 decimal places."
            ),
            solve_sig="def solve(series: dict[str, list[float]], threshold: float) -> list[tuple[str, float]]:",
            solve_spec=(
                "Compute `dd = max_drawdown_pct(prices)` for each ticker in `series`. Return `(ticker, dd)` for all "
                "tickers with `dd >= threshold`, sorted by descending `dd` then ascending `ticker`."
            ),
            helper_plus_code=(
                "def max_drawdown_pct(prices: list[float]) -> float:\n"
                "    peak = prices[0]\n"
                "    best = 0.0\n"
                "    for p in prices[1:]:\n"
                "        if p > peak:\n"
                "            peak = p\n"
                "        else:\n"
                "            dd = (peak - p) / peak\n"
                "            if dd > best:\n"
                "                best = dd\n"
                "    return round(best, 4)\n"
            ),
            helper_minus_code=(
                "def max_drawdown_pct(prices: list[float]) -> float:\n"
                "    hi = max(prices)\n"
                "    lo = min(prices)\n"
                "    return round((hi - lo) / hi, 4) if hi > 0 else 0.0\n"
            ),
            bug_description="Uses global `(max - min) / max` ignoring chronological order (false drawdown on rising series).",
            ref_solve_code=(
                "def solve(series: dict[str, list[float]], threshold: float) -> list[tuple[str, float]]:\n"
                "    out = []\n"
                "    for k, ps in series.items():\n"
                "        dd = max_drawdown_pct(ps)\n"
                "        if dd >= threshold:\n"
                "            out.append((k, dd))\n"
                "    return sorted(out, key=lambda kv: (-kv[1], kv[0]))\n"
            ),
            helper_visible_tests=("assert max_drawdown_pct([100.0, 80.0, 90.0]) == 0.2",),
            helper_hidden_tests=(
                "assert max_drawdown_pct([50.0, 100.0, 90.0]) == 0.1",
                "assert max_drawdown_pct([10.0, 20.0, 30.0]) == 0.0",
            ),
            solve_visible_tests=("assert solve({'A': [100.0, 75.0, 80.0], 'B': [100.0, 95.0]}, 0.2) == [('A', 0.25)]",),
            solve_hidden_tests=(
                "assert solve({'UP': [50.0, 80.0, 100.0], 'DIP': [50.0, 100.0, 80.0]}, 0.15) == [('DIP', 0.2)]",
                "assert solve({'X': [20.0, 100.0, 95.0], 'Y': [100.0, 60.0, 120.0]}, 0.3) == [('Y', 0.4)]",
                "assert solve({'RISE': [10.0, 20.0, 40.0]}, 0.1) == []",
            ),
        ),
        # =====================================================================
        # DOMAIN 4: Graphs, Dependencies & Trees (T16..T20)
        # =====================================================================
        CompositionTask(
            task_id="T16_reachable_nodes",
            domain="graphs_dependencies",
            title="Traverse directed graph with cycle handling and list unreachable nodes",
            helper_name="reachable_from",
            helper_sig="def reachable_from(adj: dict[str, list[str]], start: str) -> set[str]:",
            helper_spec=(
                "Return the set of all nodes reachable from `start` in directed graph `adj` (including `start` itself). "
                "Graph may contain cycles and nodes that appear only as targets (missing as keys in `adj`)."
            ),
            solve_sig="def solve(nodes: list[str], edges: list[tuple[str, str]], roots: list[str]) -> list[str]:",
            solve_spec=(
                "Build directed adjacency list from `edges`, compute the union of `reachable_from(adj, r)` over all "
                "`r` in `roots`, and return the sorted list of nodes in `nodes` that are NOT reachable from any root."
            ),
            helper_plus_code=(
                "def reachable_from(adj: dict[str, list[str]], start: str) -> set[str]:\n"
                "    seen = {start}\n"
                "    q = deque([start])\n"
                "    while q:\n"
                "        u = q.popleft()\n"
                "        for v in adj.get(u, ()):\n"
                "            if v not in seen:\n"
                "                seen.add(v)\n"
                "                q.append(v)\n"
                "    return seen\n"
            ),
            helper_minus_code=(
                "def reachable_from(adj: dict[str, list[str]], start: str) -> set[str]:\n"
                "    seen = {start}\n"
                "    for v in adj.get(start, ()):\n"
                "        seen.add(v)\n"
                "        for w in adj.get(v, ()):\n"
                "            seen.add(w)\n"
                "    return seen\n"
            ),
            bug_description="Only explores depth <= 2 instead of full transitive reachability.",
            ref_solve_code=(
                "def solve(nodes: list[str], edges: list[tuple[str, str]], roots: list[str]) -> list[str]:\n"
                "    adj = defaultdict(list)\n"
                "    for u, v in edges:\n"
                "        adj[u].append(v)\n"
                "    reach = set()\n"
                "    for r in roots:\n"
                "        reach |= reachable_from(adj, r)\n"
                "    return sorted(n for n in nodes if n not in reach)\n"
            ),
            helper_visible_tests=("assert reachable_from({'a': ['b'], 'b': ['c']}, 'a') == {'a', 'b', 'c'}",),
            helper_hidden_tests=(
                "assert reachable_from({'a': ['b'], 'b': ['c'], 'c': ['d'], 'd': ['a']}, 'a') == {'a', 'b', 'c', 'd'}",
                "assert reachable_from({'a': ['b'], 'b': ['c'], 'c': ['d'], 'd': ['e']}, 'a') == {'a', 'b', 'c', 'd', 'e'}",
            ),
            solve_visible_tests=("assert solve(['a', 'b', 'c', 'z'], [('a', 'b'), ('b', 'c')], ['a']) == ['z']",),
            solve_hidden_tests=(
                "assert solve(['a', 'b', 'c', 'd', 'e'], [('a', 'b'), ('b', 'c'), ('c', 'd')], ['a']) == ['e']",
                "assert solve(['n1', 'n2', 'n3', 'n4', 'n5'], [('n1', 'n2'), ('n2', 'n3'), ('n3', 'n4'), ('n4', 'n5'), ('n5', 'n1')], ['n1']) == []",
                "assert solve(['a', 'b', 'c', 'd', 'x'], [('a', 'b'), ('b', 'c'), ('c', 'd')], ['a']) == ['x']",
            ),
        ),
        CompositionTask(
            task_id="T17_lex_topo_sort",
            domain="graphs_dependencies",
            title="Lexicographically smallest topological sort with cycle detection",
            helper_name="lex_topo_order",
            helper_sig="def lex_topo_order(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None:",
            helper_spec=(
                "Return the lexicographically smallest topological ordering of `nodes` respecting directed prerequisite "
                "edges `(u, v)` (`u` before `v`). Use a min-heap (Kahn's algorithm) so among all zero-indegree ready "
                "nodes the alphabetically smallest is always chosen next. Return None if a cycle exists. Deduplicate "
                "repeated edges."
            ),
            solve_sig="def solve(tasks: list[str], deps: list[tuple[str, str]], batch_limit: int) -> list[list[str]] | None:",
            solve_spec=(
                "Compute `order = lex_topo_order(tasks, deps)`. If `order is None`, return None. Otherwise chunk "
                "`order` into sequential execution lists of size `batch_limit`."
            ),
            helper_plus_code=(
                "def lex_topo_order(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None:\n"
                "    indeg = {n: 0 for n in nodes}\n"
                "    adj = defaultdict(list)\n"
                "    for u, v in set(edges):\n"
                "        adj[u].append(v)\n"
                "        indeg[v] += 1\n"
                "    heap = [n for n in nodes if indeg[n] == 0]\n"
                "    heapq.heapify(heap)\n"
                "    out = []\n"
                "    while heap:\n"
                "        u = heapq.heappop(heap)\n"
                "        out.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(heap, v)\n"
                "    return out if len(out) == len(nodes) else None\n"
            ),
            helper_minus_code=(
                "def lex_topo_order(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None:\n"
                "    indeg = {n: 0 for n in nodes}\n"
                "    adj = defaultdict(list)\n"
                "    for u, v in set(edges):\n"
                "        adj[u].append(v)\n"
                "        indeg[v] += 1\n"
                "    q = deque(sorted(n for n in nodes if indeg[n] == 0))\n"
                "    out = []\n"
                "    while q:\n"
                "        u = q.popleft()\n"
                "        out.append(u)\n"
                "        for v in sorted(adj[u]):\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                q.append(v)\n"
                "    return out if len(out) == len(nodes) else None\n"
            ),
            bug_description="Uses FIFO deque instead of min-heap, so newly unlocked smaller nodes wait behind larger ready nodes.",
            ref_solve_code=(
                "def solve(tasks: list[str], deps: list[tuple[str, str]], batch_limit: int) -> list[list[str]] | None:\n"
                "    order = lex_topo_order(tasks, deps)\n"
                "    if order is None:\n"
                "        return None\n"
                "    return [order[i:i + batch_limit] for i in range(0, len(order), batch_limit)]\n"
            ),
            helper_visible_tests=("assert lex_topo_order(['b', 'a', 'c'], [('a', 'b'), ('b', 'c')]) == ['a', 'b', 'c']",),
            helper_hidden_tests=(
                "assert lex_topo_order(['a', 'b', 'c'], [('a', 'b')]) == ['a', 'b', 'c']",
                "assert lex_topo_order(['a', 'b', 'c', 'd'], [('a', 'b'), ('c', 'd')]) == ['a', 'b', 'c', 'd']",
            ),
            solve_visible_tests=("assert solve(['a', 'b', 'c'], [('a', 'b'), ('b', 'c')], 2) == [['a', 'b'], ['c']]",),
            solve_hidden_tests=(
                "assert solve(['a', 'b', 'c'], [('a', 'b')], 2) == [['a', 'b'], ['c']]",
                "assert solve(['a', 'b', 'c', 'd'], [('a', 'b'), ('c', 'd')], 2) == [['a', 'b'], ['c', 'd']]",
                "assert solve(['a', 'b', 'c', 'd'], [('b', 'a'), ('d', 'c')], 2) == [['b', 'a'], ['d', 'c']]",
            ),
        ),
        CompositionTask(
            task_id="T18_undirected_components",
            domain="graphs_dependencies",
            title="Find undirected connected components including isolated nodes",
            helper_name="connected_components",
            helper_sig="def connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:",
            helper_spec=(
                "Given all `nodes` and undirected `edges`, return all connected components (INCLUDING isolated nodes "
                "with zero edges!). Each component is sorted ascending, and the list of components is sorted by "
                "descending component size then ascending first element."
            ),
            solve_sig="def solve(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, Any]:",
            solve_spec=(
                "Compute `comps = connected_components(nodes, edges)` and return a dict with keys: "
                "`'count'` (total number of components), `'largest_size'` (size of largest component, 0 if empty), "
                "and `'singletons'` (sorted list of nodes in size-1 components)."
            ),
            helper_plus_code=(
                "def connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:\n"
                "    adj = {n: [] for n in nodes}\n"
                "    for u, v in edges:\n"
                "        adj.setdefault(u, []).append(v)\n"
                "        adj.setdefault(v, []).append(u)\n"
                "    seen = set()\n"
                "    comps = []\n"
                "    for n in sorted(adj):\n"
                "        if n in seen:\n"
                "            continue\n"
                "        q = deque([n])\n"
                "        seen.add(n)\n"
                "        comp = []\n"
                "        while q:\n"
                "            u = q.popleft()\n"
                "            comp.append(u)\n"
                "            for v in adj[u]:\n"
                "                if v not in seen:\n"
                "                    seen.add(v)\n"
                "                    q.append(v)\n"
                "        comps.append(sorted(comp))\n"
                "    comps.sort(key=lambda c: (-len(c), c[0]))\n"
                "    return comps\n"
            ),
            helper_minus_code=(
                "def connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:\n"
                "    adj = defaultdict(list)\n"
                "    for u, v in edges:\n"
                "        adj[u].append(v)\n"
                "        adj[v].append(u)\n"
                "    seen = set()\n"
                "    comps = []\n"
                "    for n in sorted(adj):\n"
                "        if n in seen:\n"
                "            continue\n"
                "        q = deque([n])\n"
                "        seen.add(n)\n"
                "        comp = []\n"
                "        while q:\n"
                "            u = q.popleft()\n"
                "            comp.append(u)\n"
                "            for v in adj[u]:\n"
                "                if v not in seen:\n"
                "                    seen.add(v)\n"
                "                    q.append(v)\n"
                "        comps.append(sorted(comp))\n"
                "    comps.sort(key=lambda c: (-len(c), c[0]))\n"
                "    return comps\n"
            ),
            bug_description="Builds adjacency only from `edges`, silently dropping isolated nodes with degree 0.",
            ref_solve_code=(
                "def solve(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, Any]:\n"
                "    comps = connected_components(nodes, edges)\n"
                "    return {\n"
                "        'count': len(comps),\n"
                "        'largest_size': len(comps[0]) if comps else 0,\n"
                "        'singletons': sorted(c[0] for c in comps if len(c) == 1),\n"
                "    }\n"
            ),
            helper_visible_tests=("assert connected_components(['a', 'b', 'c', 'd'], [('a', 'b'), ('c', 'd')]) == [['a', 'b'], ['c', 'd']]",),
            helper_hidden_tests=(
                "assert connected_components(['a', 'b', 'z'], [('a', 'b')]) == [['a', 'b'], ['z']]",
                "assert connected_components(['x', 'y'], []) == [['x'], ['y']]",
            ),
            solve_visible_tests=("assert solve(['a', 'b', 'c', 'd'], [('a', 'b'), ('c', 'd')]) == {'count': 2, 'largest_size': 2, 'singletons': []}",),
            solve_hidden_tests=(
                "assert solve(['a', 'b', 'c', 'z'], [('a', 'b')]) == {'count': 3, 'largest_size': 2, 'singletons': ['c', 'z']}",
                "assert solve(['x', 'y'], []) == {'count': 2, 'largest_size': 1, 'singletons': ['x', 'y']}",
                "assert solve(['a', 'b', 'c'], [('a', 'b'), ('b', 'a')]) == {'count': 2, 'largest_size': 2, 'singletons': ['c']}",
            ),
        ),
        CompositionTask(
            task_id="T19_shortest_path_hops",
            domain="graphs_dependencies",
            title="Unweighted shortest path distance and batch routing summary",
            helper_name="shortest_hops",
            helper_sig="def shortest_hops(adj: dict[str, list[str]], src: str, dst: str) -> int:",
            helper_spec=(
                "Return the minimum number of directed edges from `src` to `dst` in `adj`. "
                "Return 0 if `src == dst`, and -1 if `dst` is unreachable from `src`."
            ),
            solve_sig="def solve(edges: list[tuple[str, str]], queries: list[tuple[str, str]]) -> dict[str, Any]:",
            solve_spec=(
                "Build directed adjacency list from `edges` and evaluate `shortest_hops(adj, s, d)` for every "
                "`(s, d)` in `queries`. Return `{'distances': [...], 'reachable_count': k, 'max_finite': m}` "
                "where `max_finite` is the max non-negative distance (or -1 if none are reachable)."
            ),
            helper_plus_code=(
                "def shortest_hops(adj: dict[str, list[str]], src: str, dst: str) -> int:\n"
                "    if src == dst:\n"
                "        return 0\n"
                "    seen = {src}\n"
                "    q = deque([(src, 0)])\n"
                "    while q:\n"
                "        u, dist = q.popleft()\n"
                "        for v in adj.get(u, ()):\n"
                "            if v == dst:\n"
                "                return dist + 1\n"
                "            if v not in seen:\n"
                "                seen.add(v)\n"
                "                q.append((v, dist + 1))\n"
                "    return -1\n"
            ),
            helper_minus_code=(
                "def shortest_hops(adj: dict[str, list[str]], src: str, dst: str) -> int:\n"
                "    if src == dst:\n"
                "        return 0\n"
                "    seen = {src}\n"
                "    stack = [(src, 0)]\n"
                "    while stack:\n"
                "        u, dist = stack.pop()\n"
                "        for v in adj.get(u, ()):\n"
                "            if v == dst:\n"
                "                return dist + 1\n"
                "            if v not in seen:\n"
                "                seen.add(v)\n"
                "                stack.append((v, dist + 1))\n"
                "    return -1\n"
            ),
            bug_description="Uses DFS stack (`pop()`) instead of BFS queue (`popleft()`), returning non-minimal hop counts.",
            ref_solve_code=(
                "def solve(edges: list[tuple[str, str]], queries: list[tuple[str, str]]) -> dict[str, Any]:\n"
                "    adj = defaultdict(list)\n"
                "    for u, v in edges:\n"
                "        adj[u].append(v)\n"
                "    dists = [shortest_hops(adj, s, d) for s, d in queries]\n"
                "    fin = [x for x in dists if x >= 0]\n"
                "    return {'distances': dists, 'reachable_count': len(fin), 'max_finite': max(fin) if fin else -1}\n"
            ),
            helper_visible_tests=("assert shortest_hops({'a': ['b'], 'b': ['c']}, 'a', 'c') == 2",),
            helper_hidden_tests=(
                "assert shortest_hops({'a': ['b', 'c'], 'b': ['d'], 'c': ['e'], 'e': ['f'], 'f': ['d']}, 'a', 'd') == 2",
                "assert shortest_hops({'a': ['b', 'c'], 'c': ['d'], 'd': ['e'], 'b': ['e']}, 'a', 'e') == 2",
            ),
            solve_visible_tests=("assert solve([('a', 'b'), ('b', 'c')], [('a', 'c'), ('c', 'a')]) == {'distances': [2, -1], 'reachable_count': 1, 'max_finite': 2}",),
            solve_hidden_tests=(
                "assert solve([('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'e'), ('e', 'f'), ('f', 'd')], [('a', 'd')]) == {'distances': [2], 'reachable_count': 1, 'max_finite': 2}",
                "assert solve([('a', 'b'), ('a', 'c'), ('c', 'd'), ('d', 'e'), ('b', 'e')], [('a', 'e'), ('a', 'a')]) == {'distances': [2, 0], 'reachable_count': 2, 'max_finite': 2}",
                "assert solve([('s', 'x'), ('s', 'y'), ('y', 'z'), ('z', 'w'), ('w', 't'), ('x', 't')], [('s', 't')]) == {'distances': [2], 'reachable_count': 1, 'max_finite': 2}",
            ),
        ),
        CompositionTask(
            task_id="T20_alias_chain_cycle",
            domain="graphs_dependencies",
            title="Resolve alias chains safely with cycle detection",
            helper_name="resolve_alias",
            helper_sig="def resolve_alias(aliases: dict[str, str], name: str) -> str | None:",
            helper_spec=(
                "Follow `name -> aliases[name] -> ...` until reaching a canonical name not present in `aliases`. "
                "If following the chain enters a cycle (including a self-loop), return None instead of looping forever."
            ),
            solve_sig="def solve(aliases: dict[str, str], names: list[str]) -> tuple[dict[str, list[str]], list[str]]:",
            solve_spec=(
                "Resolve every `n` in `names` using `resolve_alias(aliases, n)`. Group successfully resolved names "
                "under `{canonical: sorted_names}` and collect any cyclic/unresolvable names into `cyclic_sorted`. "
                "Return `(groups, cyclic_sorted)`."
            ),
            helper_plus_code=(
                "def resolve_alias(aliases: dict[str, str], name: str) -> str | None:\n"
                "    seen = set()\n"
                "    cur = name\n"
                "    while cur in aliases:\n"
                "        if cur in seen:\n"
                "            return None\n"
                "        seen.add(cur)\n"
                "        cur = aliases[cur]\n"
                "    return cur\n"
            ),
            helper_minus_code=(
                "def resolve_alias(aliases: dict[str, str], name: str) -> str | None:\n"
                "    cur = name\n"
                "    for _ in range(3):\n"
                "        if cur not in aliases:\n"
                "            return cur\n"
                "        cur = aliases[cur]\n"
                "    return None if cur in aliases else cur\n"
            ),
            bug_description="Stops after hardcoded 3 hops, falsely returning None for valid chains of length >= 4.",
            ref_solve_code=(
                "def solve(aliases: dict[str, str], names: list[str]) -> tuple[dict[str, list[str]], list[str]]:\n"
                "    groups = defaultdict(list)\n"
                "    cyclic = []\n"
                "    for n in names:\n"
                "        target = resolve_alias(aliases, n)\n"
                "        if target is None:\n"
                "            cyclic.append(n)\n"
                "        else:\n"
                "            groups[target].append(n)\n"
                "    return ({k: sorted(v) for k, v in groups.items()}, sorted(cyclic))\n"
            ),
            helper_visible_tests=("assert resolve_alias({'a': 'b', 'b': 'c'}, 'a') == 'c'",),
            helper_hidden_tests=(
                "assert resolve_alias({'a': 'b', 'b': 'c', 'c': 'd', 'd': 'e'}, 'a') == 'e'",
                "assert resolve_alias({'x': 'y', 'y': 'x'}, 'x') is None",
            ),
            solve_visible_tests=("assert solve({'a': 'b', 'b': 'c'}, ['a', 'b', 'c']) == ({'c': ['a', 'b', 'c']}, [])",),
            solve_hidden_tests=(
                "assert solve({'a': 'b', 'b': 'c', 'c': 'd', 'd': 'e', 'x': 'y', 'y': 'x'}, ['a', 'x', 'e']) == ({'e': ['a', 'e']}, ['x'])",
                "assert solve({'k1': 'k2', 'k2': 'k3', 'k3': 'k4', 'k4': 'k5', 'k5': 'root'}, ['k1', 'k2']) == ({'root': ['k1', 'k2']}, [])",
                "assert solve({'s': 's', 'a': 'b', 'b': 'c', 'c': 'd', 'd': 'end'}, ['s', 'a']) == ({'end': ['a']}, ['s'])",
            ),
        ),
        # =====================================================================
        # DOMAIN 5: Tabular / Log Analytics & Aggregation (T21..T25)
        # =====================================================================
        CompositionTask(
            task_id="T21_access_log_error_rate",
            domain="log_analytics",
            title="Classify HTTP error codes and rank failing services",
            helper_name="parse_log_entry",
            helper_sig="def parse_log_entry(line: str) -> tuple[str, int] | None:",
            helper_spec=(
                "Parse a whitespace-separated log line of format '<timestamp> <service> <method> <path> <status_code>'. "
                "Return `(service, int(status_code))` if there are at least 5 tokens and the last token is a 3-digit "
                "integer in [100, 599]; otherwise return None. Note: `<path>` never contains spaces, and ignore any "
                "extra trailing metadata tokens ONLY if the 5th token (index 4) is the status code."
            ),
            solve_sig="def solve(lines: list[str]) -> list[tuple[str, float]]:",
            solve_spec=(
                "Parse valid entries using `parse_log_entry`. For each service, compute its error rate "
                "`(count of status >= 500) / total_requests` rounded to 4 decimals. Return `(service, error_rate)` "
                "sorted by descending error_rate then ascending service name."
            ),
            helper_plus_code=(
                "def parse_log_entry(line: str) -> tuple[str, int] | None:\n"
                "    parts = line.split()\n"
                "    if len(parts) < 5:\n"
                "        return None\n"
                "    st_tok = parts[4]\n"
                "    if not st_tok.isdigit():\n"
                "        return None\n"
                "    code = int(st_tok)\n"
                "    if not (100 <= code <= 599):\n"
                "        return None\n"
                "    return (parts[1], code)\n"
            ),
            helper_minus_code=(
                "def parse_log_entry(line: str) -> tuple[str, int] | None:\n"
                "    parts = line.split()\n"
                "    if len(parts) != 5:\n"
                "        return None\n"
                "    st_tok = parts[4]\n"
                "    if not st_tok.isdigit():\n"
                "        return None\n"
                "    code = int(st_tok)\n"
                "    if not (100 <= code <= 599):\n"
                "        return None\n"
                "    return (parts[1], code)\n"
            ),
            bug_description="Checks `len(parts) != 5`, silently dropping valid log lines with trailing latency/metadata fields.",
            ref_solve_code=(
                "def solve(lines: list[str]) -> list[tuple[str, float]]:\n"
                "    tot = Counter()\n"
                "    err = Counter()\n"
                "    for ln in lines:\n"
                "        parsed = parse_log_entry(ln)\n"
                "        if parsed is None:\n"
                "            continue\n"
                "        svc, code = parsed\n"
                "        tot[svc] += 1\n"
                "        if code >= 500:\n"
                "            err[svc] += 1\n"
                "    out = [(s, round(err[s] / tot[s], 4)) for s in tot]\n"
                "    return sorted(out, key=lambda kv: (-kv[1], kv[0]))\n"
            ),
            helper_visible_tests=("assert parse_log_entry('2026-01-01 auth GET /login 200') == ('auth', 200)",),
            helper_hidden_tests=(
                "assert parse_log_entry('2026-01-01 auth POST /login 503 ms=42') == ('auth', 503)",
                "assert parse_log_entry('2026-01-01 pay GET /ok 200 region=us trace=9') == ('pay', 200)",
            ),
            solve_visible_tests=("assert solve(['t1 auth GET /a 200', 't2 auth GET /b 500']) == [('auth', 0.5)]",),
            solve_hidden_tests=(
                "assert solve(['t1 auth GET /a 200 ms=10', 't2 auth GET /b 503 ms=99', 't3 pay GET /c 200']) == [('auth', 0.5), ('pay', 0.0)]",
                "assert solve(['t1 api GET /x 500 retry=1', 't2 api GET /y 502 retry=2']) == [('api', 1.0)]",
                "assert solve(['t1 db GET /q 200 ms=5', 't2 db GET /q 200 ms=6', 't3 db GET /q 504 ms=900']) == [('db', 0.3333)]",
            ),
        ),
        CompositionTask(
            task_id="T22_dedup_sessions",
            domain="log_analytics",
            title="Deduplicate unordered event stream and split into sessions",
            helper_name="split_sessions",
            helper_sig="def split_sessions(timestamps: list[int], gap: int) -> list[tuple[int, int]]:",
            helper_spec=(
                "Given integer event `timestamps` (possibly unsorted and with duplicates), sort and deduplicate them, "
                "then group consecutive timestamps into sessions where a new session starts ONLY when `t_next - t_prev > gap` "
                "(equal to `gap` stays in the same session). Return list of `(session_start, session_end)` tuples."
            ),
            solve_sig="def solve(user_events: dict[str, list[int]], gap: int) -> dict[str, tuple[int, int]]:",
            solve_spec=(
                "For each user, call `split_sessions(events, gap)` and return "
                "`{user: (num_sessions, total_span)}` where `total_span` is `sum(end - start for start, end in sessions)`."
            ),
            helper_plus_code=(
                "def split_sessions(timestamps: list[int], gap: int) -> list[tuple[int, int]]:\n"
                "    pts = sorted(set(timestamps))\n"
                "    if not pts:\n"
                "        return []\n"
                "    out = []\n"
                "    s = prev = pts[0]\n"
                "    for t in pts[1:]:\n"
                "        if t - prev > gap:\n"
                "            out.append((s, prev))\n"
                "            s = t\n"
                "        prev = t\n"
                "    out.append((s, prev))\n"
                "    return out\n"
            ),
            helper_minus_code=(
                "def split_sessions(timestamps: list[int], gap: int) -> list[tuple[int, int]]:\n"
                "    pts = sorted(set(timestamps))\n"
                "    if not pts:\n"
                "        return []\n"
                "    out = []\n"
                "    s = prev = pts[0]\n"
                "    for t in pts[1:]:\n"
                "        if t - prev >= gap:\n"
                "            out.append((s, prev))\n"
                "            s = t\n"
                "        prev = t\n"
                "    out.append((s, prev))\n"
                "    return out\n"
            ),
            bug_description="Uses `>= gap` instead of `> gap`, falsely splitting sessions when spacing equals `gap`.",
            ref_solve_code=(
                "def solve(user_events: dict[str, list[int]], gap: int) -> dict[str, tuple[int, int]]:\n"
                "    res = {}\n"
                "    for u, ts in user_events.items():\n"
                "        sess = split_sessions(ts, gap)\n"
                "        res[u] = (len(sess), sum(e - s for s, e in sess))\n"
                "    return res\n"
            ),
            helper_visible_tests=("assert split_sessions([10, 14, 50, 52], 10) == [(10, 14), (50, 52)]",),
            helper_hidden_tests=(
                "assert split_sessions([0, 10, 20], 10) == [(0, 20)]",
                "assert split_sessions([5, 15, 15, 30], 10) == [(5, 15), (30, 30)]",
            ),
            solve_visible_tests=("assert solve({'u1': [10, 15, 40]}, 10) == {'u1': (2, 5)}",),
            solve_hidden_tests=(
                "assert solve({'u1': [0, 10, 20], 'u2': [5, 15, 30]}, 10) == {'u1': (1, 20), 'u2': (2, 10)}",
                "assert solve({'a': [100, 105, 110]}, 5) == {'a': (1, 10)}",
                "assert solve({'b': [30, 10, 20, 20]}, 10) == {'b': (1, 20)}",
            ),
        ),
        CompositionTask(
            task_id="T23_group_exact_median",
            domain="log_analytics",
            title="Compute exact median per group and filter above threshold",
            helper_name="exact_median",
            helper_sig="def exact_median(values: list[float]) -> float:",
            helper_spec=(
                "Return the exact median of non-empty list `values` (without mutating the input): "
                "for odd length return the middle sorted element as float; for even length return the average "
                "of the two middle sorted elements `(s[n//2 - 1] + s[n//2]) / 2.0`."
            ),
            solve_sig="def solve(records: list[tuple[str, float]], min_median: float) -> list[tuple[str, float]]:",
            solve_spec=(
                "Group numeric values by group key, compute `exact_median(vals)` per group, keep groups with "
                "`median >= min_median`, and return `(group, round(median, 4))` sorted by descending median then ascending group."
            ),
            helper_plus_code=(
                "def exact_median(values: list[float]) -> float:\n"
                "    s = sorted(values)\n"
                "    n = len(s)\n"
                "    mid = n // 2\n"
                "    if n % 2 == 1:\n"
                "        return float(s[mid])\n"
                "    return (s[mid - 1] + s[mid]) / 2.0\n"
            ),
            helper_minus_code=(
                "def exact_median(values: list[float]) -> float:\n"
                "    s = sorted(values)\n"
                "    return float(s[len(s) // 2])\n"
            ),
            bug_description="Returns upper middle element `s[n // 2]` on even-length lists instead of averaging the two middle values.",
            ref_solve_code=(
                "def solve(records: list[tuple[str, float]], min_median: float) -> list[tuple[str, float]]:\n"
                "    by_g = defaultdict(list)\n"
                "    for g, v in records:\n"
                "        by_g[g].append(v)\n"
                "    out = []\n"
                "    for g, vs in by_g.items():\n"
                "        m = exact_median(vs)\n"
                "        if m >= min_median:\n"
                "            out.append((g, round(m, 4)))\n"
                "    return sorted(out, key=lambda kv: (-kv[1], kv[0]))\n"
            ),
            helper_visible_tests=("assert exact_median([3.0, 1.0, 2.0]) == 2.0",),
            helper_hidden_tests=(
                "assert exact_median([1.0, 2.0, 10.0, 20.0]) == 6.0",
                "assert exact_median([4.0, 6.0]) == 5.0",
            ),
            solve_visible_tests=("assert solve([('a', 1.0), ('a', 5.0), ('a', 3.0)], 2.5) == [('a', 3.0)]",),
            solve_hidden_tests=(
                "assert solve([('a', 1.0), ('a', 2.0), ('a', 10.0), ('a', 20.0), ('b', 7.0), ('b', 9.0)], 7.0) == [('b', 8.0)]",
                "assert solve([('x', 2.0), ('x', 4.0), ('y', 1.0), ('y', 9.0)], 3.0) == [('y', 5.0), ('x', 3.0)]",
                "assert solve([('k', 0.0), ('k', 10.0)], 6.0) == []",
            ),
        ),
        CompositionTask(
            task_id="T24_rolling_window_max",
            domain="log_analytics",
            title="Compute sliding-window maxima and count spike windows",
            helper_name="sliding_max",
            helper_sig="def sliding_max(nums: list[int], k: int) -> list[int]:",
            helper_spec=(
                "Given integers `nums` and positive window size `k`, return the list of maxima of every contiguous "
                "window of length `k` (`len(nums) - k + 1` values). If `k > len(nums)` or `nums` is empty, return []."
            ),
            solve_sig="def solve(nums: list[int], k: int, spike_delta: int) -> tuple[int, list[int]]:",
            solve_spec=(
                "Compute `maxes = sliding_max(nums, k)`. A window index `i` (`i >= 1`) is a spike if "
                "`maxes[i] - maxes[i - 1] >= spike_delta`. Return `(spike_count, maxes)`."
            ),
            helper_plus_code=(
                "def sliding_max(nums: list[int], k: int) -> list[int]:\n"
                "    if k <= 0 or k > len(nums):\n"
                "        return []\n"
                "    dq = deque()\n"
                "    out = []\n"
                "    for i, x in enumerate(nums):\n"
                "        while dq and dq[0] <= i - k:\n"
                "            dq.popleft()\n"
                "        while dq and nums[dq[-1]] <= x:\n"
                "            dq.pop()\n"
                "        dq.append(i)\n"
                "        if i >= k - 1:\n"
                "            out.append(nums[dq[0]])\n"
                "    return out\n"
            ),
            helper_minus_code=(
                "def sliding_max(nums: list[int], k: int) -> list[int]:\n"
                "    if k <= 0 or k > len(nums):\n"
                "        return []\n"
                "    dq = deque()\n"
                "    out = []\n"
                "    for i, x in enumerate(nums):\n"
                "        while dq and dq[0] < i - k:\n"
                "            dq.popleft()\n"
                "        while dq and nums[dq[-1]] <= x:\n"
                "            dq.pop()\n"
                "        dq.append(i)\n"
                "        if i >= k - 1:\n"
                "            out.append(nums[dq[0]])\n"
                "    return out\n"
            ),
            bug_description="Off-by-one eviction `dq[0] < i - k` instead of `<= i - k` retains expired max for 1 extra step.",
            ref_solve_code=(
                "def solve(nums: list[int], k: int, spike_delta: int) -> tuple[int, list[int]]:\n"
                "    mx = sliding_max(nums, k)\n"
                "    spikes = sum(1 for i in range(1, len(mx)) if mx[i] - mx[i - 1] >= spike_delta)\n"
                "    return (spikes, mx)\n"
            ),
            helper_visible_tests=("assert sliding_max([1, 3, 5, 2], 2) == [3, 5, 5]",),
            helper_hidden_tests=(
                "assert sliding_max([9, 1, 2, 3], 2) == [9, 2, 3]",
                "assert sliding_max([10, 4, 3, 2, 1], 2) == [10, 4, 3, 2]",
            ),
            solve_visible_tests=("assert solve([1, 2, 8, 9], 2, 5) == (1, [2, 8, 9])",),
            solve_hidden_tests=(
                "assert solve([9, 1, 2, 8], 2, 5) == (1, [9, 2, 8])",
                "assert solve([10, 2, 1, 7, 1], 2, 5) == (1, [10, 2, 7, 7])",
                "assert solve([8, 3, 2, 1], 2, 3) == (0, [8, 3, 2])",
            ),
        ),
        CompositionTask(
            task_id="T25_pivot_top_k",
            domain="log_analytics",
            title="Normalize case-insensitive tags and compute per-group top-k",
            helper_name="count_tags",
            helper_sig="def count_tags(tag_lists: list[list[str]]) -> dict[str, int]:",
            helper_spec=(
                "Count tag frequencies across `tag_lists` (list of tag lists per item). Strip whitespace and lowercase "
                "each tag, ignore empty tags, and deduplicate tags WITHIN the same item so a repeated tag on a single "
                "item counts only once for that item."
            ),
            solve_sig="def solve(items: list[tuple[str, list[str]]], k: int) -> dict[str, list[tuple[str, int]]]:",
            solve_spec=(
                "Group items by `bucket` (first element of tuple), count tags per bucket via `count_tags`, and return "
                "`{bucket: top_k}` where `top_k` has at most `k` `(tag, count)` pairs sorted by descending count then "
                "ascending tag."
            ),
            helper_plus_code=(
                "def count_tags(tag_lists: list[list[str]]) -> dict[str, int]:\n"
                "    c = Counter()\n"
                "    for tags in tag_lists:\n"
                "        uniq = {t.strip().lower() for t in tags if t.strip()}\n"
                "        for t in uniq:\n"
                "            c[t] += 1\n"
                "    return dict(c)\n"
            ),
            helper_minus_code=(
                "def count_tags(tag_lists: list[list[str]]) -> dict[str, int]:\n"
                "    c = Counter()\n"
                "    for tags in tag_lists:\n"
                "        for t in tags:\n"
                "            norm = t.strip().lower()\n"
                "            if norm:\n"
                "                c[norm] += 1\n"
                "    return dict(c)\n"
            ),
            bug_description="Double-counts duplicate tags appearing multiple times in the same item.",
            ref_solve_code=(
                "def solve(items: list[tuple[str, list[str]]], k: int) -> dict[str, list[tuple[str, int]]]:\n"
                "    by_b = defaultdict(list)\n"
                "    for b, tags in items:\n"
                "        by_b[b].append(tags)\n"
                "    out = {}\n"
                "    for b, tlists in by_b.items():\n"
                "        counts = count_tags(tlists)\n"
                "        out[b] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]\n"
                "    return out\n"
            ),
            helper_visible_tests=("assert count_tags([['ML', 'Py'], ['py']]) == {'ml': 1, 'py': 2}",),
            helper_hidden_tests=(
                "assert count_tags([['Py', 'py', ' PY '], ['ml']]) == {'py': 1, 'ml': 1}",
                "assert count_tags([['a', 'a', 'a']]) == {'a': 1}",
            ),
            solve_visible_tests=("assert solve([('g1', ['a', 'b']), ('g1', ['b'])], 1) == {'g1': [('b', 2)]}",),
            solve_hidden_tests=(
                "assert solve([('g1', ['spam', 'SPAM', 'spam']), ('g1', ['ok']), ('g1', ['ok'])], 1) == {'g1': [('ok', 2)]}",
                "assert solve([('g1', ['x', 'x', 'y']), ('g1', ['y'])], 2) == {'g1': [('y', 2), ('x', 1)]}",
                "assert solve([('b', ['a', 'A']), ('b', ['b'])], 2) == {'b': [('a', 1), ('b', 1)]}",
            ),
        ),
        # =====================================================================
        # DOMAIN 6: Version Numbers, Paths & Identifiers (T26..T30)
        # =====================================================================
        CompositionTask(
            task_id="T26_semver_select",
            domain="versions_paths_ids",
            title="Parse semantic versions with prerelease ordering and pick highest",
            helper_name="semver_key",
            helper_sig="def semver_key(ver: str) -> tuple[int, int, int, int, str]:",
            helper_spec=(
                "Parse a SemVer string `'MAJOR.MINOR.PATCH'` or `'MAJOR.MINOR.PATCH-PRERELEASE'` (optional leading 'v'). "
                "Return a comparable tuple `(major, minor, patch, is_release, prerelease)` where `major, minor, patch` "
                "are integers, `is_release` is `1` for stable releases (no '-') and `0` for prereleases (so stable "
                "`1.2.0` sorts HIGHER than `1.2.0-rc1`), and `prerelease` is '' for stable or the prerelease string."
            ),
            solve_sig="def solve(versions: list[str], major_cap: int) -> str | None:",
            solve_spec=(
                "Filter `versions` to those whose major version is `<= major_cap`, compare them using `semver_key`, "
                "and return the single highest version string (or None if none qualify)."
            ),
            helper_plus_code=(
                "def semver_key(ver: str) -> tuple[int, int, int, int, str]:\n"
                "    s = ver.strip()\n"
                "    if s.startswith('v'):\n"
                "        s = s[1:]\n"
                "    if '-' in s:\n"
                "        core, pre = s.split('-', 1)\n"
                "        is_rel = 0\n"
                "    else:\n"
                "        core, pre = s, ''\n"
                "        is_rel = 1\n"
                "    maj, min_, pat = map(int, core.split('.'))\n"
                "    return (maj, min_, pat, is_rel, pre)\n"
            ),
            helper_minus_code=(
                "def semver_key(ver: str) -> tuple[int, int, int, int, str]:\n"
                "    s = ver.strip()\n"
                "    if s.startswith('v'):\n"
                "        s = s[1:]\n"
                "    if '-' in s:\n"
                "        core, pre = s.split('-', 1)\n"
                "        is_rel = 1\n"
                "    else:\n"
                "        core, pre = s, ''\n"
                "        is_rel = 0\n"
                "    maj, min_, pat = map(int, core.split('.'))\n"
                "    return (maj, min_, pat, is_rel, pre)\n"
            ),
            bug_description="Inverts `is_release` flag (`1` for prerelease, `0` for stable), ranking `1.2.0-alpha` above `1.2.0`.",
            ref_solve_code=(
                "def solve(versions: list[str], major_cap: int) -> str | None:\n"
                "    cands = [v for v in versions if semver_key(v)[0] <= major_cap]\n"
                "    return max(cands, key=semver_key) if cands else None\n"
            ),
            helper_visible_tests=("assert semver_key('v1.2.10') > semver_key('v1.2.2')",),
            helper_hidden_tests=(
                "assert semver_key('1.2.0') > semver_key('1.2.0-rc1')",
                "assert semver_key('2.0.0-alpha') < semver_key('2.0.0')",
            ),
            solve_visible_tests=("assert solve(['1.2.2', '1.2.10', '2.0.0'], 1) == '1.2.10'",),
            solve_hidden_tests=(
                "assert solve(['1.2.0-rc1', '1.2.0', '1.1.9'], 1) == '1.2.0'",
                "assert solve(['2.0.0-beta', '2.0.0', '3.0.0'], 2) == '2.0.0'",
                "assert solve(['1.0.0-alpha', '1.0.0'], 1) == '1.0.0'",
            ),
        ),
        CompositionTask(
            task_id="T27_posix_path_jail",
            domain="versions_paths_ids",
            title="Normalize POSIX paths and enforce directory prefix containment",
            helper_name="normalize_posix",
            helper_sig="def normalize_posix(path: str) -> str:",
            helper_spec=(
                "Normalize an absolute POSIX path: collapse duplicate '/', resolve '.' and '..' segments "
                "(clamping '..' at root '/' so `/a/../../b` becomes `/b`), and strip any trailing '/' except for root '/'."
            ),
            solve_sig="def solve(base_dir: str, candidates: list[str]) -> list[str]:",
            solve_spec=(
                "Normalize `base = normalize_posix(base_dir)` and each candidate `p = normalize_posix(c)`. "
                "Keep normalized paths strictly inside or equal to `base` (respecting path-segment boundaries: "
                "`/app2` is NOT inside `/app`!). Return the sorted unique list of allowed normalized paths."
            ),
            helper_plus_code=(
                "def normalize_posix(path: str) -> str:\n"
                "    parts = []\n"
                "    for seg in path.split('/'):\n"
                "        if not seg or seg == '.':\n"
                "            continue\n"
                "        if seg == '..':\n"
                "            if parts:\n"
                "                parts.pop()\n"
                "        else:\n"
                "            parts.append(seg)\n"
                "    return '/' + '/'.join(parts)\n"
            ),
            helper_minus_code=(
                "def normalize_posix(path: str) -> str:\n"
                "    parts = []\n"
                "    for seg in path.split('/'):\n"
                "        if not seg or seg == '.':\n"
                "            continue\n"
                "        if seg == '..':\n"
                "            parts.pop()\n"
                "        else:\n"
                "            parts.append(seg)\n"
                "    return '/' + '/'.join(parts)\n"
            ),
            bug_description="Calls `parts.pop()` on empty list when '..' traverses past root '/', raising IndexError.",
            ref_solve_code=(
                "def solve(base_dir: str, candidates: list[str]) -> list[str]:\n"
                "    base = normalize_posix(base_dir)\n"
                "    prefix = '/' if base == '/' else base + '/'\n"
                "    allowed = set()\n"
                "    for c in candidates:\n"
                "        p = normalize_posix(c)\n"
                "        if p == base or p.startswith(prefix):\n"
                "            allowed.add(p)\n"
                "    return sorted(allowed)\n"
            ),
            helper_visible_tests=("assert normalize_posix('/a/b/../c//d/') == '/a/c/d'",),
            helper_hidden_tests=(
                "assert normalize_posix('/a/../../b') == '/b'",
                "assert normalize_posix('/../../../') == '/'",
            ),
            solve_visible_tests=("assert solve('/app', ['/app/src/../x', '/app2/y']) == ['/app/x']",),
            solve_hidden_tests=(
                "assert solve('/app', ['/a/../../app/file.py', '/../../etc/passwd']) == ['/app/file.py']",
                "assert solve('/', ['/../../../a/b', '/./c']) == ['/a/b', '/c']",
                "assert solve('/var/data', ['/x/../../var/data/a', '/var/data2/b']) == ['/var/data/a']",
            ),
        ),
        CompositionTask(
            task_id="T28_ipv4_private_filter",
            domain="versions_paths_ids",
            title="Validate strict IPv4 addresses and classify RFC1918 private IPs",
            helper_name="parse_ipv4",
            helper_sig="def parse_ipv4(addr: str) -> tuple[int, int, int, int] | None:",
            helper_spec=(
                "Validate a dotted-quad IPv4 string `a.b.c.d`. Return `(a, b, c, d)` iff there are exactly 4 decimal "
                "octets, each consists solely of ASCII digits, each is in 0..255, and NO octet has a leading zero "
                "(e.g. '0' is valid, '01' or '00' is invalid). Otherwise return None."
            ),
            solve_sig="def solve(addrs: list[str]) -> dict[str, list[str]]:",
            solve_spec=(
                "Validate each address using `parse_ipv4`. Partition valid addresses into `'private'` "
                "(`10.x.x.x`, `172.16.x.x..172.31.x.x`, `192.168.x.x`) and `'public'` (all other valid IPv4), "
                "and invalid ones into `'invalid'`. Preserve encounter order in each list."
            ),
            helper_plus_code=(
                "def parse_ipv4(addr: str) -> tuple[int, int, int, int] | None:\n"
                "    parts = addr.split('.')\n"
                "    if len(parts) != 4:\n"
                "        return None\n"
                "    nums = []\n"
                "    for p in parts:\n"
                "        if not p or not p.isascii() or not p.isdigit():\n"
                "            return None\n"
                "        if len(p) > 1 and p[0] == '0':\n"
                "            return None\n"
                "        v = int(p)\n"
                "        if not (0 <= v <= 255):\n"
                "            return None\n"
                "        nums.append(v)\n"
                "    return (nums[0], nums[1], nums[2], nums[3])\n"
            ),
            helper_minus_code=(
                "def parse_ipv4(addr: str) -> tuple[int, int, int, int] | None:\n"
                "    parts = addr.split('.')\n"
                "    if len(parts) != 4:\n"
                "        return None\n"
                "    nums = []\n"
                "    for p in parts:\n"
                "        if not p or not p.isascii() or not p.isdigit():\n"
                "            return None\n"
                "        v = int(p)\n"
                "        if not (0 <= v <= 255):\n"
                "            return None\n"
                "        nums.append(v)\n"
                "    return (nums[0], nums[1], nums[2], nums[3])\n"
            ),
            bug_description="Accepts octets with leading zeros like '01' or '00' instead of rejecting them.",
            ref_solve_code=(
                "def solve(addrs: list[str]) -> dict[str, list[str]]:\n"
                "    out = {'private': [], 'public': [], 'invalid': []}\n"
                "    for s in addrs:\n"
                "        q = parse_ipv4(s)\n"
                "        if q is None:\n"
                "            out['invalid'].append(s)\n"
                "        elif q[0] == 10 or (q[0] == 172 and 16 <= q[1] <= 31) or (q[0] == 192 and q[1] == 168):\n"
                "            out['private'].append(s)\n"
                "        else:\n"
                "            out['public'].append(s)\n"
                "    return out\n"
            ),
            helper_visible_tests=("assert parse_ipv4('192.168.0.1') == (192, 168, 0, 1)",),
            helper_hidden_tests=(
                "assert parse_ipv4('10.01.0.1') is None",
                "assert parse_ipv4('192.168.00.1') is None",
            ),
            solve_visible_tests=("assert solve(['10.0.0.1', '8.8.8.8', '999.1.1.1']) == {'private': ['10.0.0.1'], 'public': ['8.8.8.8'], 'invalid': ['999.1.1.1']}",),
            solve_hidden_tests=(
                "assert solve(['10.01.0.1', '172.16.0.1', '8.08.8.8']) == {'private': ['172.16.0.1'], 'public': [], 'invalid': ['10.01.0.1', '8.08.8.8']}",
                "assert solve(['192.168.00.1', '172.32.0.1']) == {'private': [], 'public': ['172.32.0.1'], 'invalid': ['192.168.00.1']}",
                "assert solve(['0.0.0.0', '00.0.0.0']) == {'private': [], 'public': ['0.0.0.0'], 'invalid': ['00.0.0.0']}",
            ),
        ),
        CompositionTask(
            task_id="T29_canonical_email_dedup",
            domain="versions_paths_ids",
            title="Canonicalize email addresses (+tags and dots) and count unique users",
            helper_name="canonical_email",
            helper_sig="def canonical_email(email: str) -> str:",
            helper_spec=(
                "Canonicalize an email address: strip whitespace, lowercase both local and domain parts, "
                "strip any '+...' subaddress suffix from the local part, AND remove '.' characters from the local part "
                "ONLY when the domain is 'gmail.com' (keep dots in local part for all other domains!)."
            ),
            solve_sig="def solve(emails: list[str]) -> tuple[int, dict[str, int]]:",
            solve_spec=(
                "Canonicalize every email via `canonical_email`, deduplicate exact canonical addresses, and return "
                "`(unique_total, counts_by_domain)` where `counts_by_domain` counts unique canonical users per domain."
            ),
            helper_plus_code=(
                "def canonical_email(email: str) -> str:\n"
                "    local, domain = email.strip().lower().split('@', 1)\n"
                "    if '+' in local:\n"
                "        local = local.split('+', 1)[0]\n"
                "    if domain == 'gmail.com':\n"
                "        local = local.replace('.', '')\n"
                "    return f'{local}@{domain}'\n"
            ),
            helper_minus_code=(
                "def canonical_email(email: str) -> str:\n"
                "    local, domain = email.strip().lower().split('@', 1)\n"
                "    if '+' in local:\n"
                "        local = local.split('+', 1)[0]\n"
                "    local = local.replace('.', '')\n"
                "    return f'{local}@{domain}'\n"
            ),
            bug_description="Strips dots from local part for ALL domains instead of only 'gmail.com'.",
            ref_solve_code=(
                "def solve(emails: list[str]) -> tuple[int, dict[str, int]]:\n"
                "    uniq = {canonical_email(e) for e in emails}\n"
                "    by_dom = Counter(e.split('@', 1)[1] for e in uniq)\n"
                "    return (len(uniq), dict(by_dom))\n"
            ),
            helper_visible_tests=("assert canonical_email('A.B+news@Gmail.com') == 'ab@gmail.com'",),
            helper_hidden_tests=(
                "assert canonical_email('a.b+tag@corp.org') == 'a.b@corp.org'",
                "assert canonical_email('first.last@example.com') == 'first.last@example.com'",
            ),
            solve_visible_tests=("assert solve(['a.b@gmail.com', 'ab+1@GMAIL.com']) == (1, {'gmail.com': 1})",),
            solve_hidden_tests=(
                "assert solve(['a.b@corp.org', 'ab@corp.org', 'a.b+x@gmail.com', 'ab@gmail.com']) == (3, {'corp.org': 2, 'gmail.com': 1})",
                "assert solve(['j.doe@siue.edu', 'jdoe@siue.edu']) == (2, {'siue.edu': 2})",
                "assert solve(['x.y+1@acme.io', 'xy@acme.io', 'x.y+2@acme.io']) == (2, {'acme.io': 2})",
            ),
        ),
        CompositionTask(
            task_id="T30_csv_escaped_quotes",
            domain="versions_paths_ids",
            title="Parse RFC4180 CSV row with escaped quotes and extract column",
            helper_name="parse_csv_row",
            helper_sig="def parse_csv_row(line: str) -> list[str]:",
            helper_spec=(
                "Parse a single RFC-4180 CSV row into a list of field strings. Fields enclosed in double quotes "
                "may contain commas and escaped double quotes represented as `\"\"` (two consecutive double quotes "
                "inside a quoted field decode to a single `\"`)."
            ),
            solve_sig="def solve(rows: list[str], col_idx: int) -> list[str]:",
            solve_spec=(
                "Parse every non-empty row with `parse_csv_row`, extract the field at `col_idx` (or '' if out of range), "
                "and return the list of extracted column values."
            ),
            helper_plus_code=(
                "def parse_csv_row(line: str) -> list[str]:\n"
                "    out = []\n"
                "    cur = []\n"
                "    in_q = False\n"
                "    i = 0\n"
                "    n = len(line)\n"
                "    while i < n:\n"
                "        ch = line[i]\n"
                "        if in_q:\n"
                "            if ch == '\"':\n"
                "                if i + 1 < n and line[i + 1] == '\"':\n"
                "                    cur.append('\"')\n"
                "                    i += 2\n"
                "                    continue\n"
                "                in_q = False\n"
                "            else:\n"
                "                cur.append(ch)\n"
                "        else:\n"
                "            if ch == '\"':\n"
                "                in_q = True\n"
                "            elif ch == ',':\n"
                "                out.append(''.join(cur))\n"
                "                cur = []\n"
                "            else:\n"
                "                cur.append(ch)\n"
                "        i += 1\n"
                "    out.append(''.join(cur))\n"
                "    return out\n"
            ),
            helper_minus_code=(
                "def parse_csv_row(line: str) -> list[str]:\n"
                "    out = []\n"
                "    cur = []\n"
                "    in_q = False\n"
                "    for ch in line:\n"
                "        if ch == '\"':\n"
                "            in_q = not in_q\n"
                "        elif ch == ',' and not in_q:\n"
                "            out.append(''.join(cur))\n"
                "            cur = []\n"
                "        else:\n"
                "            cur.append(ch)\n"
                "    out.append(''.join(cur))\n"
                "    return out\n"
            ),
            bug_description="Toggles `in_q` on `\"\"` instead of emitting a literal quote character.",
            ref_solve_code=(
                "def solve(rows: list[str], col_idx: int) -> list[str]:\n"
                "    res = []\n"
                "    for r in rows:\n"
                "        if not r:\n"
                "            continue\n"
                "        cols = parse_csv_row(r)\n"
                "        res.append(cols[col_idx] if col_idx < len(cols) else '')\n"
                "    return res\n"
            ),
            helper_visible_tests=("assert parse_csv_row('a,\"b,c\",d') == ['a', 'b,c', 'd']",),
            helper_hidden_tests=(
                "assert parse_csv_row('\"he said \"\"hi\"\"\",2') == ['he said \"hi\"', '2']",
                "assert parse_csv_row('x,\"a\"\"b,c\",y') == ['x', 'a\"b,c', 'y']",
            ),
            solve_visible_tests=("assert solve(['1,\"hello, world\",3', '2,plain,4'], 1) == ['hello, world', 'plain']",),
            solve_hidden_tests=(
                "assert solve(['1,\"say \"\"ok\"\"\",z', '2,\"a\"\"b\",w'], 1) == ['say \"ok\"', 'a\"b']",
                "assert solve(['\"\"\"quoted\"\"\",end'], 0) == ['\"quoted\"']",
                "assert solve(['k,\"12\"\" monitor, HD\",99'], 1) == ['12\" monitor, HD']",
            ),
        ),
    ]


def _build_tasks_domains_7_to_12() -> list[CompositionTask]:
    return [
        # =====================================================================
        # DOMAIN 7: Collections, Searching & Indexing (T31..T35)
        # =====================================================================
        CompositionTask(
            task_id="T31_closed_range_count",
            domain="collections_searching",
            title="Count elements in closed ranges with duplicate handling",
            helper_name="lower_bound",
            helper_sig="def lower_bound(arr: list[int], target: int) -> int:",
            helper_spec=(
                "Given a sorted non-decreasing list `arr` (which may contain duplicate values) and integer `target`, "
                "return the SMALLEST index `i` in `0..len(arr)` such that `arr[i] >= target` (identical to `bisect_left`)."
            ),
            solve_sig="def solve(nums: list[int], queries: list[tuple[int, int]]) -> list[int]:",
            solve_spec=(
                "Sort `nums` once into `arr`. For each closed interval query `(lo, hi)` with `lo <= hi`, "
                "compute how many elements satisfy `lo <= x <= hi` using `lower_bound(arr, hi + 1) - lower_bound(arr, lo)` "
                "and return the list of counts."
            ),
            helper_plus_code=(
                "def lower_bound(arr: list[int], target: int) -> int:\n"
                "    lo, hi = 0, len(arr)\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid\n"
                "    return lo\n"
            ),
            helper_minus_code=(
                "def lower_bound(arr: list[int], target: int) -> int:\n"
                "    lo, hi = 0, len(arr)\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] <= target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid\n"
                "    return lo\n"
            ),
            bug_description="Uses `<= target` (upper_bound / bisect_right) instead of `< target` (lower_bound / bisect_left).",
            ref_solve_code=(
                "def solve(nums: list[int], queries: list[tuple[int, int]]) -> list[int]:\n"
                "    arr = sorted(nums)\n"
                "    return [lower_bound(arr, hi + 1) - lower_bound(arr, lo) for lo, hi in queries]\n"
            ),
            helper_visible_tests=("assert lower_bound([1, 3, 5, 7], 4) == 2",),
            helper_hidden_tests=(
                "assert lower_bound([1, 2, 2, 2, 5], 2) == 1",
                "assert lower_bound([1, 3, 5], 3) == 1",
            ),
            solve_visible_tests=("assert solve([1, 3, 5, 9], [(2, 6), (10, 12)]) == [2, 0]",),
            solve_hidden_tests=(
                "assert solve([1, 2, 2, 2, 5], [(2, 2), (1, 2)]) == [3, 4]",
                "assert solve([10, 20, 20, 30], [(10, 20), (20, 30)]) == [3, 3]",
                "assert solve([5, 5, 5], [(5, 5)]) == [3]",
            ),
        ),
        CompositionTask(
            task_id="T32_stable_partition",
            domain="collections_searching",
            title="Stably partition priority items and compute prefix weights",
            helper_name="partition_high",
            helper_sig="def partition_high(items: list[tuple[str, int]], cutoff: int) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:",
            helper_spec=(
                "Split `items` of `(name, priority)` into `(high, low)` where `high` contains items with "
                "`priority >= cutoff` and `low` contains items with `priority < cutoff`. Preserve original relative "
                "order inside both `high` and `low`."
            ),
            solve_sig="def solve(items: list[tuple[str, int]], cutoff: int, capacity: int) -> list[str]:",
            solve_spec=(
                "Partition `items` via `partition_high(items, cutoff)`, form the ordered schedule `high + low`, "
                "and greedily select names from the front while the cumulative priority sum stays `<= capacity` "
                "(skip items that do not fit and keep scanning). Return the list of selected item names."
            ),
            helper_plus_code=(
                "def partition_high(items: list[tuple[str, int]], cutoff: int) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:\n"
                "    hi = [it for it in items if it[1] >= cutoff]\n"
                "    lo = [it for it in items if it[1] < cutoff]\n"
                "    return (hi, lo)\n"
            ),
            helper_minus_code=(
                "def partition_high(items: list[tuple[str, int]], cutoff: int) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:\n"
                "    hi = [it for it in items if it[1] > cutoff]\n"
                "    lo = [it for it in items if it[1] <= cutoff]\n"
                "    return (hi, lo)\n"
            ),
            bug_description="Uses strict `> cutoff` instead of `>= cutoff`, demoting exact-boundary items into `low`.",
            ref_solve_code=(
                "def solve(items: list[tuple[str, int]], cutoff: int, capacity: int) -> list[str]:\n"
                "    hi, lo = partition_high(items, cutoff)\n"
                "    chosen = []\n"
                "    used = 0\n"
                "    for name, p in hi + lo:\n"
                "        if used + p <= capacity:\n"
                "            chosen.append(name)\n"
                "            used += p\n"
                "    return chosen\n"
            ),
            helper_visible_tests=("assert partition_high([('a', 9), ('b', 2)], 5) == ([('a', 9)], [('b', 2)])",),
            helper_hidden_tests=(
                "assert partition_high([('a', 5), ('b', 3), ('c', 5)], 5) == ([('a', 5), ('c', 5)], [('b', 3)])",
                "assert partition_high([('x', 10)], 10) == ([('x', 10)], [])",
            ),
            solve_visible_tests=("assert solve([('a', 2), ('b', 8), ('c', 3)], 5, 10) == ['b', 'a']",),
            solve_hidden_tests=(
                "assert solve([('a', 4), ('b', 5), ('c', 3)], 5, 6) == ['b']",
                "assert solve([('low', 4), ('edge', 5), ('hi', 6)], 5, 11) == ['edge', 'hi']",
                "assert solve([('a', 3), ('b', 5), ('c', 5)], 5, 10) == ['b', 'c']",
            ),
        ),
        CompositionTask(
            task_id="T33_strict_majority_votes",
            domain="collections_searching",
            title="Find strict-majority winner (> n/2) across election districts",
            helper_name="majority_winner",
            helper_sig="def majority_winner(votes: list[str]) -> str | None:",
            helper_spec=(
                "Return the candidate string appearing STRICTLY MORE than `len(votes) / 2` times in `votes` "
                "(i.e. `count * 2 > len(votes)`). Return None if `votes` is empty or no candidate has a strict majority "
                "(an exact 50% tie has NO strict majority and MUST return None)."
            ),
            solve_sig="def solve(districts: dict[str, list[str]]) -> tuple[dict[str, str | None], list[str]]:",
            solve_spec=(
                "Compute `winner = majority_winner(ballots)` for each district. Return `(results_by_district, contested)` "
                "where `contested` is the sorted list of district names whose winner is None."
            ),
            helper_plus_code=(
                "def majority_winner(votes: list[str]) -> str | None:\n"
                "    if not votes:\n"
                "        return None\n"
                "    cand, cnt = Counter(votes).most_common(1)[0]\n"
                "    return cand if cnt * 2 > len(votes) else None\n"
            ),
            helper_minus_code=(
                "def majority_winner(votes: list[str]) -> str | None:\n"
                "    if not votes:\n"
                "        return None\n"
                "    cand, cnt = Counter(votes).most_common(1)[0]\n"
                "    return cand if cnt * 2 >= len(votes) else None\n"
            ),
            bug_description="Uses `>=` instead of strict `>`, falsely declaring a winner on exact 50% ties.",
            ref_solve_code=(
                "def solve(districts: dict[str, list[str]]) -> tuple[dict[str, str | None], list[str]]:\n"
                "    res = {d: majority_winner(vs) for d, vs in districts.items()}\n"
                "    contested = sorted(d for d, w in res.items() if w is None)\n"
                "    return (res, contested)\n"
            ),
            helper_visible_tests=("assert majority_winner(['a', 'b', 'a']) == 'a'",),
            helper_hidden_tests=(
                "assert majority_winner(['a', 'b']) is None",
                "assert majority_winner(['a', 'a', 'b', 'c']) is None",
            ),
            solve_visible_tests=("assert solve({'d1': ['x', 'x', 'y'], 'd2': ['a', 'b', 'c']}) == ({'d1': 'x', 'd2': None}, ['d2'])",),
            solve_hidden_tests=(
                "assert solve({'d1': ['a', 'b'], 'd2': ['a', 'a', 'b', 'c']}) == ({'d1': None, 'd2': None}, ['d1', 'd2'])",
                "assert solve({'d1': ['x', 'y', 'x', 'y'], 'd2': ['z']}) == ({'d1': None, 'd2': 'z'}, ['d1'])",
                "assert solve({'a': ['p', 'p', 'q', 'q']}) == ({'a': None}, ['a'])",
            ),
        ),
        CompositionTask(
            task_id="T34_longest_strict_inc_run",
            domain="collections_searching",
            title="Find longest strictly increasing contiguous run across series",
            helper_name="longest_inc_run",
            helper_sig="def longest_inc_run(nums: list[int]) -> int:",
            helper_spec=(
                "Return the length of the longest contiguous subarray of `nums` that is STRICTLY increasing "
                "(`nums[i] > nums[i - 1]`). Equal consecutive values (`nums[i] == nums[i - 1]`) BREAK the run. "
                "Return 0 if `nums` is empty."
            ),
            solve_sig="def solve(series: dict[str, list[int]], min_len: int) -> list[tuple[str, int]]:",
            solve_spec=(
                "Compute `r = longest_inc_run(vals)` for each series, keep those with `r >= min_len`, and return "
                "`(name, r)` sorted by descending `r` then ascending `name`."
            ),
            helper_plus_code=(
                "def longest_inc_run(nums: list[int]) -> int:\n"
                "    if not nums:\n"
                "        return 0\n"
                "    best = cur = 1\n"
                "    for i in range(1, len(nums)):\n"
                "        if nums[i] > nums[i - 1]:\n"
                "            cur += 1\n"
                "            if cur > best:\n"
                "                best = cur\n"
                "        else:\n"
                "            cur = 1\n"
                "    return best\n"
            ),
            helper_minus_code=(
                "def longest_inc_run(nums: list[int]) -> int:\n"
                "    if not nums:\n"
                "        return 0\n"
                "    best = cur = 1\n"
                "    for i in range(1, len(nums)):\n"
                "        if nums[i] >= nums[i - 1]:\n"
                "            cur += 1\n"
                "            if cur > best:\n"
                "                best = cur\n"
                "        else:\n"
                "            cur = 1\n"
                "    return best\n"
            ),
            bug_description="Uses `>=` (non-decreasing) instead of strict `>`, counting plateaus as increasing runs.",
            ref_solve_code=(
                "def solve(series: dict[str, list[int]], min_len: int) -> list[tuple[str, int]]:\n"
                "    out = []\n"
                "    for name, vals in series.items():\n"
                "        r = longest_inc_run(vals)\n"
                "        if r >= min_len:\n"
                "            out.append((name, r))\n"
                "    return sorted(out, key=lambda kv: (-kv[1], kv[0]))\n"
            ),
            helper_visible_tests=("assert longest_inc_run([1, 2, 5, 3, 4]) == 3",),
            helper_hidden_tests=(
                "assert longest_inc_run([1, 2, 2, 3, 4]) == 3",
                "assert longest_inc_run([5, 5, 5, 5]) == 1",
            ),
            solve_visible_tests=("assert solve({'a': [1, 2, 4, 1], 'b': [9, 8]}, 3) == [('a', 3)]",),
            solve_hidden_tests=(
                "assert solve({'flat': [2, 2, 2, 2], 'rise': [1, 2, 2, 3, 4]}, 3) == [('rise', 3)]",
                "assert solve({'x': [1, 1, 2, 2, 3], 'y': [1, 2, 3]}, 3) == [('y', 3)]",
                "assert solve({'p': [3, 3, 3]}, 2) == []",
            ),
        ),
        CompositionTask(
            task_id="T35_ordered_weight_chunks",
            domain="collections_searching",
            title="Pack ordered items into weight-capped batches and measure slack",
            helper_name="pack_ordered_batches",
            helper_sig="def pack_ordered_batches(weights: list[int], cap: int) -> list[list[int]]:",
            helper_spec=(
                "Greedily pack non-negative `weights` in exact given order into contiguous batches whose sum is `<= cap`. "
                "Start a new batch ONLY when `cur_sum + w > cap` (so `cur_sum + w == cap` MUST fit in the current batch!). "
                "Assume every `w <= cap`. Return [] if `weights` is empty."
            ),
            solve_sig="def solve(weights: list[int], cap: int) -> tuple[int, int]:",
            solve_spec=(
                "Pack `weights` into batches using `pack_ordered_batches(weights, cap)` and return "
                "`(num_batches, total_unused_capacity)` where `total_unused_capacity = sum(cap - sum(b) for b in batches)`."
            ),
            helper_plus_code=(
                "def pack_ordered_batches(weights: list[int], cap: int) -> list[list[int]]:\n"
                "    if not weights:\n"
                "        return []\n"
                "    batches = []\n"
                "    cur = []\n"
                "    s = 0\n"
                "    for w in weights:\n"
                "        if cur and s + w > cap:\n"
                "            batches.append(cur)\n"
                "            cur = [w]\n"
                "            s = w\n"
                "        else:\n"
                "            cur.append(w)\n"
                "            s += w\n"
                "    if cur:\n"
                "        batches.append(cur)\n"
                "    return batches\n"
            ),
            helper_minus_code=(
                "def pack_ordered_batches(weights: list[int], cap: int) -> list[list[int]]:\n"
                "    if not weights:\n"
                "        return []\n"
                "    batches = []\n"
                "    cur = []\n"
                "    s = 0\n"
                "    for w in weights:\n"
                "        if cur and s + w >= cap:\n"
                "            batches.append(cur)\n"
                "            cur = [w]\n"
                "            s = w\n"
                "        else:\n"
                "            cur.append(w)\n"
                "            s += w\n"
                "    if cur:\n"
                "        batches.append(cur)\n"
                "    return batches\n"
            ),
            bug_description="Uses `s + w >= cap` instead of `> cap`, spilling exact-capacity items into a new batch.",
            ref_solve_code=(
                "def solve(weights: list[int], cap: int) -> tuple[int, int]:\n"
                "    batches = pack_ordered_batches(weights, cap)\n"
                "    slack = sum(cap - sum(b) for b in batches)\n"
                "    return (len(batches), slack)\n"
            ),
            helper_visible_tests=("assert pack_ordered_batches([3, 4, 6, 2], 10) == [[3, 4], [6, 2]]",),
            helper_hidden_tests=(
                "assert pack_ordered_batches([4, 6, 5, 5], 10) == [[4, 6], [5, 5]]",
                "assert pack_ordered_batches([2, 3, 5], 10) == [[2, 3, 5]]",
            ),
            solve_visible_tests=("assert solve([3, 4, 6, 2], 10) == (2, 5)",),
            solve_hidden_tests=(
                "assert solve([4, 6, 5, 5], 10) == (2, 0)",
                "assert solve([2, 3, 5], 10) == (1, 0)",
                "assert solve([5, 5, 10], 10) == (2, 0)",
            ),
        ),
        # =====================================================================
        # DOMAIN 8: Matrices, Grids & Geometry (T36..T40)
        # =====================================================================
        CompositionTask(
            task_id="T36_rotate_rect_grid",
            domain="matrices_geometry",
            title="Rotate rectangular grid 90 degrees clockwise and extract row sums",
            helper_name="rotate_cw",
            helper_sig="def rotate_cw(grid: list[list[int]]) -> list[list[int]]:",
            helper_spec=(
                "Rotate a non-empty rectangular `R x C` grid (R may differ from C!) by 90 degrees CLOCKWISE "
                "to produce a `C x R` grid: `out[c][R - 1 - r] = grid[r][c]`."
            ),
            solve_sig="def solve(grid: list[list[int]], turns: int) -> tuple[list[int], list[int]]:",
            solve_spec=(
                "Rotate `grid` clockwise `turns % 4` times using `rotate_cw`. Return `(row_sums, first_row)` "
                "of the final rotated grid."
            ),
            helper_plus_code=(
                "def rotate_cw(grid: list[list[int]]) -> list[list[int]]:\n"
                "    rows, cols = len(grid), len(grid[0])\n"
                "    return [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]\n"
            ),
            helper_minus_code=(
                "def rotate_cw(grid: list[list[int]]) -> list[list[int]]:\n"
                "    rows, cols = len(grid), len(grid[0])\n"
                "    return [[grid[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]\n"
            ),
            bug_description="Rotates 90 degrees COUNTER-clockwise instead of clockwise.",
            ref_solve_code=(
                "def solve(grid: list[list[int]], turns: int) -> tuple[list[int], list[int]]:\n"
                "    cur = [list(row) for row in grid]\n"
                "    for _ in range(turns % 4):\n"
                "        cur = rotate_cw(cur)\n"
                "    return ([sum(row) for row in cur], cur[0])\n"
            ),
            helper_visible_tests=("assert rotate_cw([[1, 1], [1, 1]]) == [[1, 1], [1, 1]]",),
            helper_hidden_tests=(
                "assert rotate_cw([[1, 2, 3], [4, 5, 6]]) == [[4, 1], [5, 2], [6, 3]]",
                "assert rotate_cw([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]",
            ),
            solve_visible_tests=("assert solve([[1, 2], [3, 4]], 2) == ([7, 3], [4, 3])",),
            solve_hidden_tests=(
                "assert solve([[1, 2, 3], [4, 5, 6]], 1) == ([5, 7, 9], [4, 1])",
                "assert solve([[1, 2], [3, 4]], 1) == ([4, 6], [3, 1])",
                "assert solve([[10, 20], [30, 40]], 3) == ([60, 40], [20, 40])",
            ),
        ),
        CompositionTask(
            task_id="T37_bbox_overlap_area",
            domain="matrices_geometry",
            title="Compute axis-aligned rectangle intersection area and total overlap",
            helper_name="rect_intersection",
            helper_sig="def rect_intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:",
            helper_spec=(
                "Given two axis-aligned rectangles `(x1, y1, x2, y2)` with `x1 <= x2` and `y1 <= y2`, "
                "return their exact intersection area: `max(0, min(ax2, bx2) - max(ax1, bx1)) * "
                "max(0, min(ay2, by2) - max(ay1, by1))`. Return 0 if disjoint or touching only on an edge/corner."
            ),
            solve_sig="def solve(rects: list[tuple[int, int, int, int]]) -> tuple[int, int]:",
            solve_spec=(
                "Evaluate `rect_intersection(rects[i], rects[j])` over all unordered pairs `i < j`. "
                "Return `(overlapping_pair_count, sum_of_pairwise_intersection_areas)`."
            ),
            helper_plus_code=(
                "def rect_intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:\n"
                "    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))\n"
                "    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))\n"
                "    return dx * dy\n"
            ),
            helper_minus_code=(
                "def rect_intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:\n"
                "    dx = min(a[2], b[2]) - max(a[0], b[0])\n"
                "    dy = min(a[3], b[3]) - max(a[1], b[1])\n"
                "    return max(0, dx * dy)\n"
            ),
            bug_description="Multiplies signed `dx * dy` BEFORE clamping to 0, so two negative deltas (disjoint in both X and Y) produce a positive phantom area!",
            ref_solve_code=(
                "def solve(rects: list[tuple[int, int, int, int]]) -> tuple[int, int]:\n"
                "    cnt = 0\n"
                "    tot = 0\n"
                "    for i in range(len(rects)):\n"
                "        for j in range(i + 1, len(rects)):\n"
                "            area = rect_intersection(rects[i], rects[j])\n"
                "            if area > 0:\n"
                "                cnt += 1\n"
                "                tot += area\n"
                "    return (cnt, tot)\n"
            ),
            helper_visible_tests=("assert rect_intersection((0, 0, 4, 4), (2, 2, 6, 6)) == 4",),
            helper_hidden_tests=(
                "assert rect_intersection((0, 0, 2, 2), (5, 5, 7, 7)) == 0",
                "assert rect_intersection((0, 0, 1, 1), (3, 4, 5, 6)) == 0",
            ),
            solve_visible_tests=("assert solve([(0, 0, 4, 4), (2, 2, 6, 6), (2, 5, 6, 7)]) == (2, 8)",),
            solve_hidden_tests=(
                "assert solve([(0, 0, 2, 2), (5, 5, 7, 7)]) == (0, 0)",
                "assert solve([(0, 0, 3, 3), (1, 1, 4, 4), (10, 10, 12, 12)]) == (1, 4)",
                "assert solve([(0, 0, 1, 1), (4, 4, 5, 5), (8, 8, 9, 9)]) == (0, 0)",
            ),
        ),
        CompositionTask(
            task_id="T38_grid_island_4conn",
            domain="matrices_geometry",
            title="Flood-fill 4-connected land regions and summarize island sizes",
            helper_name="flood_island",
            helper_sig="def flood_island(grid: list[list[int]], start_r: int, start_c: int) -> set[tuple[int, int]]:",
            helper_spec=(
                "Given binary grid `grid` (1=land, 0=water), return the set of all `(r, c)` land cells reachable from "
                "`(start_r, start_c)` using strictly 4-directional adjacency (up, down, left, right — NOT diagonals!). "
                "Return empty set if `grid[start_r][start_c] != 1`."
            ),
            solve_sig="def solve(grid: list[list[int]]) -> list[int]:",
            solve_spec=(
                "Use `flood_island` to find all distinct 4-connected land islands in `grid`, and return their cell counts "
                "sorted in descending order."
            ),
            helper_plus_code=(
                "def flood_island(grid: list[list[int]], start_r: int, start_c: int) -> set[tuple[int, int]]:\n"
                "    if grid[start_r][start_c] != 1:\n"
                "        return set()\n"
                "    R, C = len(grid), len(grid[0])\n"
                "    seen = {(start_r, start_c)}\n"
                "    q = deque([(start_r, start_c)])\n"
                "    while q:\n"
                "        r, c = q.popleft()\n"
                "        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):\n"
                "            nr, nc = r + dr, c + dc\n"
                "            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == 1 and (nr, nc) not in seen:\n"
                "                seen.add((nr, nc))\n"
                "                q.append((nr, nc))\n"
                "    return seen\n"
            ),
            helper_minus_code=(
                "def flood_island(grid: list[list[int]], start_r: int, start_c: int) -> set[tuple[int, int]]:\n"
                "    if grid[start_r][start_c] != 1:\n"
                "        return set()\n"
                "    R, C = len(grid), len(grid[0])\n"
                "    seen = {(start_r, start_c)}\n"
                "    q = deque([(start_r, start_c)])\n"
                "    while q:\n"
                "        r, c = q.popleft()\n"
                "        for dr in (-1, 0, 1):\n"
                "            for dc in (-1, 0, 1):\n"
                "                if dr == 0 and dc == 0:\n"
                "                    continue\n"
                "                nr, nc = r + dr, c + dc\n"
                "                if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == 1 and (nr, nc) not in seen:\n"
                "                    seen.add((nr, nc))\n"
                "                    q.append((nr, nc))\n"
                "    return seen\n"
            ),
            bug_description="Uses 8-directional adjacency (including diagonals) instead of strict 4-directional adjacency.",
            ref_solve_code=(
                "def solve(grid: list[list[int]]) -> list[int]:\n"
                "    visited = set()\n"
                "    sizes = []\n"
                "    for r in range(len(grid)):\n"
                "        for c in range(len(grid[0])):\n"
                "            if grid[r][c] == 1 and (r, c) not in visited:\n"
                "                comp = flood_island(grid, r, c)\n"
                "                visited |= comp\n"
                "                sizes.append(len(comp))\n"
                "    return sorted(sizes, reverse=True)\n"
            ),
            helper_visible_tests=("assert flood_island([[1, 1, 0], [0, 1, 0], [0, 0, 0]], 0, 0) == {(0, 0), (0, 1), (1, 1)}",),
            helper_hidden_tests=(
                "assert flood_island([[1, 0], [0, 1]], 0, 0) == {(0, 0)}",
                "assert flood_island([[1, 0, 1], [0, 1, 0]], 0, 0) == {(0, 0)}",
            ),
            solve_visible_tests=("assert solve([[1, 1, 0], [0, 0, 0], [0, 0, 1]]) == [2, 1]",),
            solve_hidden_tests=(
                "assert solve([[1, 0], [0, 1]]) == [1, 1]",
                "assert solve([[1, 0, 1], [0, 1, 0], [1, 0, 1]]) == [1, 1, 1, 1, 1]",
                "assert solve([[1, 1, 0], [0, 0, 1], [0, 0, 1]]) == [2, 2]",
            ),
        ),
        CompositionTask(
            task_id="T39_prefix_sum_2d",
            domain="matrices_geometry",
            title="Build 2D prefix sums and answer submatrix sum queries",
            helper_name="build_prefix_2d",
            helper_sig="def build_prefix_2d(mat: list[list[int]]) -> list[list[int]]:",
            helper_spec=(
                "Given an `R x C` matrix `mat`, return an `(R + 1) x (C + 1)` 2D prefix sum table `P` where "
                "`P[r][c]` equals the sum of `mat[i][j]` for all `0 <= i < r` and `0 <= j < c` "
                "(so `P[0][*] == 0` and `P[*][0] == 0`)."
            ),
            solve_sig="def solve(mat: list[list[int]], queries: list[tuple[int, int, int, int]]) -> list[int]:",
            solve_spec=(
                "Build `P = build_prefix_2d(mat)` once, then for each inclusive rectangle query `(r1, c1, r2, c2)` "
                "compute `P[r2+1][c2+1] - P[r1][c2+1] - P[r2+1][c1] + P[r1][c1]` and return the list of sums."
            ),
            helper_plus_code=(
                "def build_prefix_2d(mat: list[list[int]]) -> list[list[int]]:\n"
                "    R, C = len(mat), len(mat[0])\n"
                "    P = [[0] * (C + 1) for _ in range(R + 1)]\n"
                "    for r in range(1, R + 1):\n"
                "        for c in range(1, C + 1):\n"
                "            P[r][c] = mat[r - 1][c - 1] + P[r - 1][c] + P[r][c - 1] - P[r - 1][c - 1]\n"
                "    return P\n"
            ),
            helper_minus_code=(
                "def build_prefix_2d(mat: list[list[int]]) -> list[list[int]]:\n"
                "    R, C = len(mat), len(mat[0])\n"
                "    P = [[0] * (C + 1) for _ in range(R + 1)]\n"
                "    for r in range(1, R + 1):\n"
                "        for c in range(1, C + 1):\n"
                "            P[r][c] = mat[r - 1][c - 1] + P[r - 1][c] + P[r][c - 1]\n"
                "    return P\n"
            ),
            bug_description="Forgets to subtract `P[r - 1][c - 1]` (inclusion-exclusion), double-counting top-left quadrants.",
            ref_solve_code=(
                "def solve(mat: list[list[int]], queries: list[tuple[int, int, int, int]]) -> list[int]:\n"
                "    P = build_prefix_2d(mat)\n"
                "    return [P[r2 + 1][c2 + 1] - P[r1][c2 + 1] - P[r2 + 1][c1] + P[r1][c1] for r1, c1, r2, c2 in queries]\n"
            ),
            helper_visible_tests=("assert build_prefix_2d([[2, 3]]) == [[0, 0, 0], [0, 2, 5]]",),
            helper_hidden_tests=(
                "assert build_prefix_2d([[1, 2], [3, 4]]) == [[0, 0, 0], [0, 1, 3], [0, 4, 10]]",
                "assert build_prefix_2d([[5, 1], [2, 1]])[2][2] == 9",
            ),
            solve_visible_tests=("assert solve([[2, 3, 4]], [(0, 1, 0, 2)]) == [7]",),
            solve_hidden_tests=(
                "assert solve([[1, 2], [3, 4]], [(0, 0, 1, 1), (1, 1, 1, 1)]) == [10, 4]",
                "assert solve([[1, 1, 1], [1, 1, 1], [1, 1, 1]], [(0, 0, 2, 2), (1, 1, 2, 2)]) == [9, 4]",
                "assert solve([[2, 0], [0, 5]], [(0, 0, 1, 1), (0, 1, 1, 1)]) == [7, 5]",
            ),
        ),
        CompositionTask(
            task_id="T40_nearest_hub_manhattan",
            domain="matrices_geometry",
            title="Select nearest hub by Manhattan distance with deterministic tie-break",
            helper_name="nearest_hub",
            helper_sig="def nearest_hub(point: tuple[int, int], hubs: list[tuple[str, int, int]]) -> str:",
            helper_spec=(
                "Given `point = (px, py)` and non-empty `hubs` of `(hub_id, hx, hy)`, return the `hub_id` with "
                "minimum Manhattan distance `|px - hx| + |py - hy|`. Break exact distance ties by the "
                "LEXICOGRAPHICALLY SMALLEST `hub_id`."
            ),
            solve_sig="def solve(points: list[tuple[int, int]], hubs: list[tuple[str, int, int]]) -> dict[str, int]:",
            solve_spec=(
                "Assign each point in `points` to `nearest_hub(pt, hubs)` and return `{hub_id: assigned_count}` "
                "including ONLY hubs that received at least 1 point."
            ),
            helper_plus_code=(
                "def nearest_hub(point: tuple[int, int], hubs: list[tuple[str, int, int]]) -> str:\n"
                "    px, py = point\n"
                "    return min(hubs, key=lambda h: (abs(px - h[1]) + abs(py - h[2]), h[0]))[0]\n"
            ),
            helper_minus_code=(
                "def nearest_hub(point: tuple[int, int], hubs: list[tuple[str, int, int]]) -> str:\n"
                "    px, py = point\n"
                "    return min(hubs, key=lambda h: abs(px - h[1]) + abs(py - h[2]))[0]\n"
            ),
            bug_description="Breaks distance ties by list input order instead of lexicographically smallest `hub_id`.",
            ref_solve_code=(
                "def solve(points: list[tuple[int, int]], hubs: list[tuple[str, int, int]]) -> dict[str, int]:\n"
                "    return dict(Counter(nearest_hub(p, hubs) for p in points))\n"
            ),
            helper_visible_tests=("assert nearest_hub((0, 0), [('west', 10, 0), ('east', 1, 1)]) == 'east'",),
            helper_hidden_tests=(
                "assert nearest_hub((1, 1), [('z_hub', 0, 1), ('a_hub', 2, 1)]) == 'a_hub'",
                "assert nearest_hub((0, 0), [('b', 1, 0), ('a', 0, 1)]) == 'a'",
            ),
            solve_visible_tests=("assert solve([(0, 0), (10, 0)], [('west', 9, 0), ('east', 1, 0)]) == {'east': 1, 'west': 1}",),
            solve_hidden_tests=(
                "assert solve([(1, 1), (1, 1)], [('z_hub', 0, 1), ('a_hub', 2, 1)]) == {'a_hub': 2}",
                "assert solve([(0, 0), (2, 0)], [('b', 1, 0), ('a', 0, 1), ('c', 2, 1)]) == {'a': 1, 'b': 1}",
                "assert solve([(5, 5)], [('hub2', 5, 6), ('hub1', 6, 5)]) == {'hub1': 1}",
            ),
        ),
        # =====================================================================
        # DOMAIN 9: Caching, Rate-Limiting & State Machines (T41..T45)
        # =====================================================================
        CompositionTask(
            task_id="T41_lru_cache_hit_recency",
            domain="caching_state_machines",
            title="Simulate LRU cache step updating recency on hits",
            helper_name="lru_step",
            helper_sig="def lru_step(order: list[str], key: str, capacity: int) -> tuple[bool, list[str]]:",
            helper_spec=(
                "Given current LRU cache keys `order` (oldest at index 0, most-recently-used at index -1) and "
                "positive `capacity`, process an access to `key` WITHOUT mutating `order`. "
                "On a HIT (`key in order`): return `(True, new_order)` moving `key` to the MOST-RECENTLY-USED end! "
                "On a MISS: append `key` to the end, evicting index 0 if length exceeds `capacity`, and return `(False, new_order)`."
            ),
            solve_sig="def solve(keys: list[str], capacity: int) -> tuple[int, list[str]]:",
            solve_spec=(
                "Start from empty cache `order = []`, apply `lru_step(order, k, capacity)` for each `k` in `keys`, "
                "and return `(total_hits, final_order)`."
            ),
            helper_plus_code=(
                "def lru_step(order: list[str], key: str, capacity: int) -> tuple[bool, list[str]]:\n"
                "    nxt = list(order)\n"
                "    if key in nxt:\n"
                "        nxt.remove(key)\n"
                "        nxt.append(key)\n"
                "        return (True, nxt)\n"
                "    nxt.append(key)\n"
                "    if len(nxt) > capacity:\n"
                "        nxt.pop(0)\n"
                "    return (False, nxt)\n"
            ),
            helper_minus_code=(
                "def lru_step(order: list[str], key: str, capacity: int) -> tuple[bool, list[str]]:\n"
                "    nxt = list(order)\n"
                "    if key in nxt:\n"
                "        return (True, nxt)\n"
                "    nxt.append(key)\n"
                "    if len(nxt) > capacity:\n"
                "        nxt.pop(0)\n"
                "    return (False, nxt)\n"
            ),
            bug_description="FIFO bug: does not refresh `key` to MRU position on cache hit.",
            ref_solve_code=(
                "def solve(keys: list[str], capacity: int) -> tuple[int, list[str]]:\n"
                "    order = []\n"
                "    hits = 0\n"
                "    for k in keys:\n"
                "        hit, order = lru_step(order, k, capacity)\n"
                "        if hit:\n"
                "            hits += 1\n"
                "    return (hits, order)\n"
            ),
            helper_visible_tests=("assert lru_step(['a', 'b'], 'c', 2) == (False, ['b', 'c'])",),
            helper_hidden_tests=(
                "assert lru_step(['a', 'b'], 'a', 2) == (True, ['b', 'a'])",
                "assert lru_step(['x', 'y', 'z'], 'x', 3) == (True, ['y', 'z', 'x'])",
            ),
            solve_visible_tests=("assert solve(['a', 'b', 'c', 'c'], 2) == (1, ['b', 'c'])",),
            solve_hidden_tests=(
                "assert solve(['a', 'b', 'a', 'c', 'a'], 2) == (2, ['c', 'a'])",
                "assert solve(['x', 'y', 'x', 'z', 'y'], 2) == (1, ['z', 'y'])",
                "assert solve(['a', 'b', 'c', 'a', 'd', 'a'], 3) == (2, ['c', 'd', 'a'])",
            ),
        ),
        CompositionTask(
            task_id="T42_token_bucket_cap",
            domain="caching_state_machines",
            title="Simulate token bucket rate limiter with burst cap",
            helper_name="bucket_step",
            helper_sig="def bucket_step(tokens: int, elapsed: int, rate: int, max_cap: int, cost: int) -> tuple[bool, int]:",
            helper_spec=(
                "Refill `tokens` by `elapsed * rate`, CLAMPING the refilled balance to at most `max_cap` "
                "(`refilled = min(max_cap, tokens + elapsed * rate)`). If `refilled >= cost`, consume `cost` "
                "and return `(True, refilled - cost)`; otherwise return `(False, refilled)`."
            ),
            solve_sig="def solve(requests: list[tuple[int, int]], rate: int, max_cap: int) -> tuple[int, int]:",
            solve_spec=(
                "Start at time `t = 0` with full bucket `tokens = max_cap`. For each `(ts, cost)` in non-decreasing "
                "timestamp order, set `elapsed = ts - prev_ts`, call `bucket_step(tokens, elapsed, rate, max_cap, cost)`, "
                "and update `prev_ts = ts`. Return `(allowed_count, throttled_count)`."
            ),
            helper_plus_code=(
                "def bucket_step(tokens: int, elapsed: int, rate: int, max_cap: int, cost: int) -> tuple[bool, int]:\n"
                "    refilled = min(max_cap, tokens + elapsed * rate)\n"
                "    if refilled >= cost:\n"
                "        return (True, refilled - cost)\n"
                "    return (False, refilled)\n"
            ),
            helper_minus_code=(
                "def bucket_step(tokens: int, elapsed: int, rate: int, max_cap: int, cost: int) -> tuple[bool, int]:\n"
                "    refilled = tokens + elapsed * rate\n"
                "    if refilled >= cost:\n"
                "        return (True, refilled - cost)\n"
                "    return (False, refilled)\n"
            ),
            bug_description="Never clamps refilled tokens to `max_cap`, allowing unbounded burst accumulation after idle time.",
            ref_solve_code=(
                "def solve(requests: list[tuple[int, int]], rate: int, max_cap: int) -> tuple[int, int]:\n"
                "    tokens = max_cap\n"
                "    prev_t = 0\n"
                "    ok = bad = 0\n"
                "    for ts, cost in requests:\n"
                "        allowed, tokens = bucket_step(tokens, ts - prev_t, rate, max_cap, cost)\n"
                "        prev_t = ts\n"
                "        if allowed:\n"
                "            ok += 1\n"
                "        else:\n"
                "            bad += 1\n"
                "    return (ok, bad)\n"
            ),
            helper_visible_tests=("assert bucket_step(2, 2, 1, 10, 3) == (True, 1)",),
            helper_hidden_tests=(
                "assert bucket_step(5, 10, 2, 10, 12) == (False, 10)",
                "assert bucket_step(8, 5, 1, 10, 6) == (True, 4)",
            ),
            solve_visible_tests=("assert solve([(0, 4), (1, 4), (2, 2)], 1, 5) == (2, 1)",),
            solve_hidden_tests=(
                "assert solve([(100, 5), (100, 5)], 1, 6) == (1, 1)",
                "assert solve([(50, 10), (50, 2)], 2, 8) == (1, 1)",
                "assert solve([(10, 4), (10, 4), (10, 4)], 2, 8) == (2, 1)",
            ),
        ),
        CompositionTask(
            task_id="T43_wal_compaction_tombstones",
            domain="caching_state_machines",
            title="Apply WAL put/delete operations and replay live key-value store",
            helper_name="apply_wal_op",
            helper_sig="def apply_wal_op(store: dict[str, int], op: tuple[str, str, int | None]) -> None:",
            helper_spec=(
                "Apply a single write-ahead log operation in-place on `store`: "
                "`('PUT', k, v)` sets `store[k] = v`; "
                "`('ADD', k, delta)` adds `delta` to `store.get(k, 0)`; "
                "`('DEL', k, None)` removes `k` from `store` if present (no-op if absent)."
            ),
            solve_sig="def solve(ops: list[tuple[str, str, int | None]]) -> dict[str, int]:",
            solve_spec=(
                "Initialize an empty dict `store = {}`, apply each op in `ops` via `apply_wal_op(store, op)`, "
                "and return `store`."
            ),
            helper_plus_code=(
                "def apply_wal_op(store: dict[str, int], op: tuple[str, str, int | None]) -> None:\n"
                "    kind, k, val = op\n"
                "    if kind == 'PUT':\n"
                "        store[k] = int(val)\n"
                "    elif kind == 'ADD':\n"
                "        store[k] = store.get(k, 0) + int(val)\n"
                "    elif kind == 'DEL':\n"
                "        store.pop(k, None)\n"
            ),
            helper_minus_code=(
                "def apply_wal_op(store: dict[str, int], op: tuple[str, str, int | None]) -> None:\n"
                "    kind, k, val = op\n"
                "    if kind == 'PUT':\n"
                "        store[k] = int(val)\n"
                "    elif kind == 'ADD':\n"
                "        store[k] = store.get(k, 0) + int(val)\n"
                "    elif kind == 'DEL':\n"
                "        store[k] = 0\n"
            ),
            bug_description="Sets `store[k] = 0` on `'DEL'` instead of removing the key.",
            ref_solve_code=(
                "def solve(ops: list[tuple[str, str, int | None]]) -> dict[str, int]:\n"
                "    store = {}\n"
                "    for op in ops:\n"
                "        apply_wal_op(store, op)\n"
                "    return store\n"
            ),
            helper_visible_tests=("d = {}; apply_wal_op(d, ('PUT', 'a', 5)); apply_wal_op(d, ('ADD', 'a', 3)); assert d == {'a': 8}",),
            helper_hidden_tests=(
                "d = {'a': 5}; apply_wal_op(d, ('DEL', 'a', None)); assert d == {}",
                "d = {}; apply_wal_op(d, ('DEL', 'missing', None)); assert d == {}",
            ),
            solve_visible_tests=("assert solve([('PUT', 'x', 2), ('ADD', 'x', 3), ('ADD', 'y', 1)]) == {'x': 5, 'y': 1}",),
            solve_hidden_tests=(
                "assert solve([('PUT', 'a', 10), ('DEL', 'a', None), ('PUT', 'b', 2)]) == {'b': 2}",
                "assert solve([('DEL', 'ghost', None), ('ADD', 'k', 4)]) == {'k': 4}",
                "assert solve([('PUT', 'a', 1), ('DEL', 'a', None), ('ADD', 'a', 5)]) == {'a': 5} and solve([('PUT', 'a', 1), ('DEL', 'a', None)]) == {}",
            ),
        ),
        CompositionTask(
            task_id="T44_fsm_deadlock_states",
            domain="caching_state_machines",
            title="Identify deadlock states ignoring self-loops as escape transitions",
            helper_name="has_escape_edge",
            helper_sig="def has_escape_edge(transitions: dict[str, list[str]], state: str) -> bool:",
            helper_spec=(
                "Return True iff `state` has at least one outgoing transition to a DIFFERENT state (`nxt != state`). "
                "A state with no outgoing edges OR only self-loops (`state -> state`) has NO escape edge and MUST return False."
            ),
            solve_sig="def solve(states: list[str], transitions: dict[str, list[str]], terminal: set[str]) -> list[str]:",
            solve_spec=(
                "Return the sorted list of non-terminal states (`s in states` and `s not in terminal`) that are "
                "deadlocked (`not has_escape_edge(transitions, s)`)."
            ),
            helper_plus_code=(
                "def has_escape_edge(transitions: dict[str, list[str]], state: str) -> bool:\n"
                "    return any(nxt != state for nxt in transitions.get(state, ()))\n"
            ),
            helper_minus_code=(
                "def has_escape_edge(transitions: dict[str, list[str]], state: str) -> bool:\n"
                "    return len(transitions.get(state, ())) > 0\n"
            ),
            bug_description="Counts self-loops `state -> state` as valid escape transitions.",
            ref_solve_code=(
                "def solve(states: list[str], transitions: dict[str, list[str]], terminal: set[str]) -> list[str]:\n"
                "    return sorted(s for s in states if s not in terminal and not has_escape_edge(transitions, s))\n"
            ),
            helper_visible_tests=("assert has_escape_edge({'s0': ['s1'], 's1': []}, 's0') is True",),
            helper_hidden_tests=(
                "assert has_escape_edge({'s0': ['s0']}, 's0') is False",
                "assert has_escape_edge({'s0': ['s0', 's0']}, 's0') is False",
            ),
            solve_visible_tests=("assert solve(['s0', 's1', 'done'], {'s0': ['s1'], 's1': []}, {'done'}) == ['s1']",),
            solve_hidden_tests=(
                "assert solve(['s0', 'trap', 'done'], {'s0': ['trap'], 'trap': ['trap']}, {'done'}) == ['trap']",
                "assert solve(['a', 'b', 'c'], {'a': ['a'], 'b': ['b', 'c'], 'c': []}, {'c'}) == ['a']",
                "assert solve(['loop1', 'loop2'], {'loop1': ['loop1'], 'loop2': []}, set()) == ['loop1', 'loop2']",
            ),
        ),
        CompositionTask(
            task_id="T45_patch_line_splice",
            domain="caching_state_machines",
            title="Apply sequential line-based text splice operations safely",
            helper_name="apply_splice",
            helper_sig="def apply_splice(lines: list[str], start: int, delete_count: int, insert_lines: list[str]) -> list[str]:",
            helper_spec=(
                "Return a NEW list (do not mutate `lines`) formed by deleting `delete_count` lines starting at 0-based "
                "index `start` and inserting `insert_lines` at `start`. Specifically: "
                "`lines[:start] + list(insert_lines) + lines[start + delete_count:]`."
            ),
            solve_sig="def solve(initial: list[str], edits: list[tuple[int, int, list[str]]]) -> list[str]:",
            solve_spec=(
                "Apply each `(start, delete_count, insert_lines)` edit sequentially to `initial` using `apply_splice`, "
                "and return the final list of lines."
            ),
            helper_plus_code=(
                "def apply_splice(lines: list[str], start: int, delete_count: int, insert_lines: list[str]) -> list[str]:\n"
                "    return lines[:start] + list(insert_lines) + lines[start + delete_count:]\n"
            ),
            helper_minus_code=(
                "def apply_splice(lines: list[str], start: int, delete_count: int, insert_lines: list[str]) -> list[str]:\n"
                "    end = start + max(1, delete_count)\n"
                "    return lines[:start] + list(insert_lines) + lines[end:]\n"
            ),
            bug_description="Forces `max(1, delete_count)`, erroneously deleting 1 line on pure insertions (`delete_count == 0`).",
            ref_solve_code=(
                "def solve(initial: list[str], edits: list[tuple[int, int, list[str]]]) -> list[str]:\n"
                "    cur = list(initial)\n"
                "    for st, dc, ins in edits:\n"
                "        cur = apply_splice(cur, st, dc, ins)\n"
                "    return cur\n"
            ),
            helper_visible_tests=("assert apply_splice(['a', 'b', 'c'], 1, 1, ['B']) == ['a', 'B', 'c']",),
            helper_hidden_tests=(
                "assert apply_splice(['a', 'b'], 1, 0, ['x']) == ['a', 'x', 'b']",
                "assert apply_splice(['a', 'b'], 0, 0, ['head']) == ['head', 'a', 'b']",
            ),
            solve_visible_tests=("assert solve(['a', 'b', 'c'], [(1, 1, ['B1', 'B2']), (0, 1, [])]) == ['B1', 'B2', 'c']",),
            solve_hidden_tests=(
                "assert solve(['a', 'c'], [(1, 0, ['b']), (0, 0, ['start'])]) == ['start', 'a', 'b', 'c']",
                "assert solve(['x', 'y'], [(1, 0, ['mid']), (2, 1, ['Y'])]) == ['x', 'mid', 'Y']",
                "assert solve(['1', '2'], [(2, 0, ['3']), (0, 0, ['0'])]) == ['0', '1', '2', '3']",
            ),
        ),
        # =====================================================================
        # DOMAIN 10: Statistics, Scoring & Ranking (T46..T50)
        # =====================================================================
        CompositionTask(
            task_id="T46_linear_percentile",
            domain="statistics_ranking",
            title="Compute linearly interpolated percentile and flag outliers",
            helper_name="linear_percentile",
            helper_sig="def linear_percentile(values: list[float], q: float) -> float:",
            helper_spec=(
                "Given non-empty `values` and quantile `q` in `[0.0, 100.0]`, sort `values` into `s` of length `n` "
                "and compute linear interpolation at position `pos = (q / 100.0) * (n - 1)`: "
                "let `lo = int(math.floor(pos))`, `hi = int(math.ceil(pos))`, `frac = pos - lo`, and return "
                "`s[lo] + frac * (s[hi] - s[lo])`."
            ),
            solve_sig="def solve(records: list[tuple[str, float]], q: float) -> list[str]:",
            solve_spec=(
                "Compute cutoff `thr = linear_percentile([v for _, v in records], q)` and return the sorted list of "
                "record names whose value is greater than or equal to `thr` (`v >= thr`)."
            ),
            helper_plus_code=(
                "def linear_percentile(values: list[float], q: float) -> float:\n"
                "    s = sorted(values)\n"
                "    pos = (q / 100.0) * (len(s) - 1)\n"
                "    lo = int(math.floor(pos))\n"
                "    hi = int(math.ceil(pos))\n"
                "    return s[lo] + (pos - lo) * (s[hi] - s[lo])\n"
            ),
            helper_minus_code=(
                "def linear_percentile(values: list[float], q: float) -> float:\n"
                "    s = sorted(values)\n"
                "    idx = int((q / 100.0) * (len(s) - 1))\n"
                "    return float(s[idx])\n"
            ),
            bug_description="Truncates index with `int(...)` instead of linearly interpolating between `s[lo]` and `s[hi]`.",
            ref_solve_code=(
                "def solve(records: list[tuple[str, float]], q: float) -> list[str]:\n"
                "    thr = linear_percentile([v for _, v in records], q)\n"
                "    return sorted(k for k, v in records if v >= thr)\n"
            ),
            helper_visible_tests=("assert linear_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == 30.0",),
            helper_hidden_tests=(
                "assert linear_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0",
                "assert linear_percentile([0.0, 100.0], 25.0) == 25.0",
            ),
            solve_visible_tests=("assert solve([('a', 10.0), ('b', 20.0), ('c', 30.0)], 50.0) == ['b', 'c']",),
            solve_hidden_tests=(
                "assert solve([('a', 10.0), ('b', 20.0), ('c', 30.0), ('d', 40.0)], 50.0) == ['c', 'd']",
                "assert solve([('a', 0.0), ('b', 20.0), ('c', 55.0), ('d', 100.0)], 75.0) == ['d']",
                "assert solve([('a', 0.0), ('b', 100.0)], 25.0) == ['b']",
            ),
        ),
        CompositionTask(
            task_id="T47_f1_score_zero_div",
            domain="statistics_ranking",
            title="Compute precision/recall F1 safely and select optimal threshold",
            helper_name="binary_f1",
            helper_sig="def binary_f1(y_true: list[int], y_pred: list[int]) -> float:",
            helper_spec=(
                "Compute binary F1 score for positive class `1`: `2 * tp / (2 * tp + fp + fn)`. "
                "If `tp == 0` (including when `y_pred` is all zeros or `y_true` is all zeros), return `0.0` cleanly "
                "without raising ZeroDivisionError."
            ),
            solve_sig="def solve(scores: list[float], labels: list[int], thresholds: list[float]) -> tuple[float, float]:",
            solve_spec=(
                "For each threshold `t` in `thresholds`, predict `1` iff `s >= t` else `0`, and score with "
                "`binary_f1(labels, preds)`. Return `(best_threshold, round(best_f1, 4))`, breaking F1 ties by the "
                "SMALLEST threshold."
            ),
            helper_plus_code=(
                "def binary_f1(y_true: list[int], y_pred: list[int]) -> float:\n"
                "    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)\n"
                "    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)\n"
                "    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)\n"
                "    denom = 2 * tp + fp + fn\n"
                "    return (2.0 * tp / denom) if denom > 0 else 0.0\n"
            ),
            helper_minus_code=(
                "def binary_f1(y_true: list[int], y_pred: list[int]) -> float:\n"
                "    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)\n"
                "    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)\n"
                "    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)\n"
                "    prec = tp / (tp + fp)\n"
                "    rec = tp / (tp + fn)\n"
                "    return 2.0 * prec * rec / (prec + rec)\n"
            ),
            bug_description="Divides by `(tp + fp)` or `(prec + rec)` without zero guards, crashing when `y_pred` is all-0 or `tp == 0`.",
            ref_solve_code=(
                "def solve(scores: list[float], labels: list[int], thresholds: list[float]) -> tuple[float, float]:\n"
                "    best_t, best_f1 = None, -1.0\n"
                "    for t in sorted(thresholds):\n"
                "        preds = [1 if s >= t else 0 for s in scores]\n"
                "        f1 = binary_f1(labels, preds)\n"
                "        if f1 > best_f1:\n"
                "            best_f1 = f1\n"
                "            best_t = t\n"
                "    return (best_t, round(best_f1, 4))\n"
            ),
            helper_visible_tests=("assert round(binary_f1([1, 0, 1, 0], [1, 1, 1, 0]), 4) == 0.8",),
            helper_hidden_tests=(
                "assert binary_f1([1, 0, 1], [0, 0, 0]) == 0.0",
                "assert binary_f1([1, 0], [0, 1]) == 0.0",
            ),
            solve_visible_tests=("assert solve([0.9, 0.4, 0.8, 0.1], [1, 0, 1, 0], [0.5, 0.7]) == (0.5, 1.0)",),
            solve_hidden_tests=(
                "assert solve([0.2, 0.8, 0.6], [0, 1, 1], [0.5, 0.95]) == (0.5, 1.0)",
                "assert solve([0.1, 0.2], [1, 0], [0.5, 0.9]) == (0.5, 0.0)",
                "assert solve([0.3, 0.7], [1, 0], [0.5, 0.2]) == (0.2, 0.6667)",
            ),
        ),
        CompositionTask(
            task_id="T48_weighted_jaccard",
            domain="statistics_ranking",
            title="Compute weighted Jaccard (multiset) similarity and rank pairs",
            helper_name="weighted_jaccard",
            helper_sig="def weighted_jaccard(a: dict[str, int], b: dict[str, int]) -> float:",
            helper_spec=(
                "Given non-negative count dicts `a` and `b`, compute weighted (Ruzicka / multiset) Jaccard similarity: "
                "`sum(min(a.get(k,0), b.get(k,0))) / sum(max(a.get(k,0), b.get(k,0)))` over `k in a | b`. "
                "If both dicts have total weight 0, return 1.0."
            ),
            solve_sig="def solve(docs: dict[str, dict[str, int]], min_sim: float) -> list[tuple[str, str, float]]:",
            solve_spec=(
                "Evaluate `weighted_jaccard` on all unordered document pairs `(d1 < d2)`, keep pairs with "
                "`sim >= min_sim`, and return `(d1, d2, round(sim, 4))` sorted by descending rounded sim then `(d1, d2)`."
            ),
            helper_plus_code=(
                "def weighted_jaccard(a: dict[str, int], b: dict[str, int]) -> float:\n"
                "    keys = set(a) | set(b)\n"
                "    num = sum(min(a.get(k, 0), b.get(k, 0)) for k in keys)\n"
                "    den = sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)\n"
                "    return 1.0 if den == 0 else num / den\n"
            ),
            helper_minus_code=(
                "def weighted_jaccard(a: dict[str, int], b: dict[str, int]) -> float:\n"
                "    sa = {k for k, v in a.items() if v > 0}\n"
                "    sb = {k for k, v in b.items() if v > 0}\n"
                "    u = sa | sb\n"
                "    return 1.0 if not u else len(sa & sb) / len(u)\n"
            ),
            bug_description="Ignores weights and computes unweighted binary set Jaccard.",
            ref_solve_code=(
                "def solve(docs: dict[str, dict[str, int]], min_sim: float) -> list[tuple[str, str, float]]:\n"
                "    names = sorted(docs)\n"
                "    out = []\n"
                "    for i in range(len(names)):\n"
                "        for j in range(i + 1, len(names)):\n"
                "            sim = weighted_jaccard(docs[names[i]], docs[names[j]])\n"
                "            if sim >= min_sim:\n"
                "                out.append((names[i], names[j], round(sim, 4)))\n"
                "    return sorted(out, key=lambda t: (-t[2], t[0], t[1]))\n"
            ),
            helper_visible_tests=("assert weighted_jaccard({'x': 1, 'y': 1}, {'x': 1, 'z': 1}) == 1 / 3",),
            helper_hidden_tests=(
                "assert weighted_jaccard({'x': 10, 'y': 1}, {'x': 1, 'y': 1}) == 2 / 11",
                "assert weighted_jaccard({'a': 4}, {'a': 2}) == 0.5",
            ),
            solve_visible_tests=("assert solve({'d1': {'a': 1, 'b': 1}, 'd2': {'a': 1, 'b': 1}}, 0.5) == [('d1', 'd2', 1.0)]",),
            solve_hidden_tests=(
                "assert solve({'d1': {'a': 10, 'b': 1}, 'd2': {'a': 1, 'b': 1}}, 0.5) == []",
                "assert solve({'d1': {'a': 4}, 'd2': {'a': 2}, 'd3': {'a': 4}}, 0.5) == [('d1', 'd3', 1.0), ('d1', 'd2', 0.5), ('d2', 'd3', 0.5)]",
                "assert solve({'x': {'k': 5, 'm': 5}, 'y': {'k': 5, 'm': 1}}, 0.5) == [('x', 'y', 0.6)]",
            ),
        ),
        CompositionTask(
            task_id="T49_zscore_zero_std",
            domain="statistics_ranking",
            title="Compute population z-scores handling constant series safely",
            helper_name="pop_zscores",
            helper_sig="def pop_zscores(values: list[float]) -> list[float]:",
            helper_spec=(
                "Return population z-scores `(x - mean) / std` for each `x` in non-empty `values`, where "
                "`std = sqrt(sum((x - mean)**2) / len(values))`. If `std == 0.0` (all values equal), return "
                "`[0.0] * len(values)` without raising ZeroDivisionError."
            ),
            solve_sig="def solve(metrics: dict[str, list[float]], z_cut: float) -> dict[str, list[int]]:",
            solve_spec=(
                "For each metric series, compute `zs = pop_zscores(vals)` and return `{name: anomaly_indices}` "
                "where `anomaly_indices` is the list of 0-based indices with `abs(z) >= z_cut`."
            ),
            helper_plus_code=(
                "def pop_zscores(values: list[float]) -> list[float]:\n"
                "    n = len(values)\n"
                "    mu = sum(values) / n\n"
                "    var = sum((x - mu) ** 2 for x in values) / n\n"
                "    sd = math.sqrt(var)\n"
                "    if sd == 0.0:\n"
                "        return [0.0] * n\n"
                "    return [(x - mu) / sd for x in values]\n"
            ),
            helper_minus_code=(
                "def pop_zscores(values: list[float]) -> list[float]:\n"
                "    n = len(values)\n"
                "    mu = sum(values) / n\n"
                "    var = sum((x - mu) ** 2 for x in values) / n\n"
                "    sd = math.sqrt(var)\n"
                "    return [(x - mu) / sd for x in values]\n"
            ),
            bug_description="Divides by `sd == 0.0` on constant series, raising ZeroDivisionError.",
            ref_solve_code=(
                "def solve(metrics: dict[str, list[float]], z_cut: float) -> dict[str, list[int]]:\n"
                "    return {k: [i for i, z in enumerate(pop_zscores(vs)) if abs(z) >= z_cut] for k, vs in metrics.items()}\n"
            ),
            helper_visible_tests=("assert [round(z, 2) for z in pop_zscores([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])] == [-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0]",),
            helper_hidden_tests=(
                "assert pop_zscores([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]",
                "assert pop_zscores([7.0]) == [0.0]",
            ),
            solve_visible_tests=("assert solve({'cpu': [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]}, 1.5) == {'cpu': [0, 7]}",),
            solve_hidden_tests=(
                "assert solve({'flat': [3.0, 3.0, 3.0], 'spike': [1.0, 1.0, 1.0, 9.0]}, 1.5) == {'flat': [], 'spike': [3]}",
                "assert solve({'one': [42.0]}, 1.0) == {'one': []}",
                "assert solve({'z': [0.0, 0.0]}, 0.5) == {'z': []}",
            ),
        ),
        CompositionTask(
            task_id="T50_competition_rank_ties",
            domain="statistics_ranking",
            title="Assign standard competition ranks (1, 2, 2, 4) and filter podium",
            helper_name="competition_ranks",
            helper_sig="def competition_ranks(scores: list[tuple[str, int]]) -> list[tuple[str, int]]:",
            helper_spec=(
                "Given `(name, score)` pairs, assign standard competition ranks (`1, 2, 2, 4` — higher score gets "
                "smaller rank number; tied scores share the same rank and skip subsequent ranks). Return `(name, rank)` "
                "sorted by ascending rank then ascending `name`."
            ),
            solve_sig="def solve(scores: list[tuple[str, int]], max_rank: int) -> list[tuple[str, int]]:",
            solve_spec=(
                "Compute `ranked = competition_ranks(scores)` and return all `(name, rank)` entries with `rank <= max_rank`."
            ),
            helper_plus_code=(
                "def competition_ranks(scores: list[tuple[str, int]]) -> list[tuple[str, int]]:\n"
                "    ordered = sorted(scores, key=lambda kv: (-kv[1], kv[0]))\n"
                "    out = []\n"
                "    prev_s = None\n"
                "    cur_rank = 0\n"
                "    for idx, (name, sc) in enumerate(ordered, start=1):\n"
                "        if sc != prev_s:\n"
                "            cur_rank = idx\n"
                "            prev_s = sc\n"
                "        out.append((name, cur_rank))\n"
                "    return out\n"
            ),
            helper_minus_code=(
                "def competition_ranks(scores: list[tuple[str, int]]) -> list[tuple[str, int]]:\n"
                "    ordered = sorted(scores, key=lambda kv: (-kv[1], kv[0]))\n"
                "    out = []\n"
                "    prev_s = None\n"
                "    cur_rank = 0\n"
                "    for name, sc in ordered:\n"
                "        if sc != prev_s:\n"
                "            cur_rank += 1\n"
                "            prev_s = sc\n"
                "        out.append((name, cur_rank))\n"
                "    return out\n"
            ),
            bug_description="Computes dense ranks (`1, 2, 2, 3`) instead of standard competition ranks (`1, 2, 2, 4`).",
            ref_solve_code=(
                "def solve(scores: list[tuple[str, int]], max_rank: int) -> list[tuple[str, int]]:\n"
                "    return [(n, r) for n, r in competition_ranks(scores) if r <= max_rank]\n"
            ),
            helper_visible_tests=("assert competition_ranks([('b', 20), ('a', 30), ('c', 10)]) == [('a', 1), ('b', 2), ('c', 3)]",),
            helper_hidden_tests=(
                "assert competition_ranks([('a', 30), ('b', 20), ('c', 20), ('d', 10)]) == [('a', 1), ('b', 2), ('c', 2), ('d', 4)]",
                "assert competition_ranks([('x', 10), ('y', 10), ('z', 5)]) == [('x', 1), ('y', 1), ('z', 3)]",
            ),
            solve_visible_tests=("assert solve([('a', 50), ('b', 40), ('c', 30), ('d', 10)], 3) == [('a', 1), ('b', 2), ('c', 3)]",),
            solve_hidden_tests=(
                "assert solve([('a', 30), ('b', 20), ('c', 20), ('d', 10)], 3) == [('a', 1), ('b', 2), ('c', 2)]",
                "assert solve([('x', 10), ('y', 10), ('z', 5)], 2) == [('x', 1), ('y', 1)]",
                "assert solve([('a', 9), ('b', 9), ('c', 9), ('d', 8)], 3) == [('a', 1), ('b', 1), ('c', 1)]",
            ),
        ),
        # =====================================================================
        # DOMAIN 11: Encoding, Compression & Serialization (T51..T55)
        # =====================================================================
        CompositionTask(
            task_id="T51_rle_decode_multidigit",
            domain="encoding_serialization",
            title="Decode run-length strings with multi-digit counts and verify ratio",
            helper_name="rle_decode",
            helper_sig="def rle_decode(encoded: str) -> str:",
            helper_spec=(
                "Decode a run-length encoded string consisting of `<positive_integer><single_alpha_char>` pairs "
                "(where the count may have MULTIPLE digits, e.g. '12a3b' -> 'aaaaaaaaaaaabbb'). "
                "Return '' for empty input."
            ),
            solve_sig="def solve(items: list[str]) -> list[tuple[str, int]]:",
            solve_spec=(
                "Decode each encoded string using `rle_decode` and return `(decoded, len(decoded) - len(enc))` "
                "for every input string (bytes saved by encoding)."
            ),
            helper_plus_code=(
                "def rle_decode(encoded: str) -> str:\n"
                "    out = []\n"
                "    num = 0\n"
                "    for ch in encoded:\n"
                "        if ch.isdigit():\n"
                "            num = num * 10 + int(ch)\n"
                "        else:\n"
                "            out.append(ch * num)\n"
                "            num = 0\n"
                "    return ''.join(out)\n"
            ),
            helper_minus_code=(
                "def rle_decode(encoded: str) -> str:\n"
                "    out = []\n"
                "    for i in range(0, len(encoded), 2):\n"
                "        out.append(encoded[i + 1] * int(encoded[i]))\n"
                "    return ''.join(out)\n"
            ),
            bug_description="Assumes every run count is a single digit (stepping by 2), crashing or corrupting counts >= 10.",
            ref_solve_code=(
                "def solve(items: list[str]) -> list[tuple[str, int]]:\n"
                "    res = []\n"
                "    for enc in items:\n"
                "        dec = rle_decode(enc)\n"
                "        res.append((dec, len(dec) - len(enc)))\n"
                "    return res\n"
            ),
            helper_visible_tests=("assert rle_decode('3a2b1c') == 'aaabbc'",),
            helper_hidden_tests=(
                "assert rle_decode('12a2b') == 'aaaaaaaaaaaabb'",
                "assert rle_decode('10x') == 'xxxxxxxxxx'",
            ),
            solve_visible_tests=("assert solve(['4a2b']) == [('aaaabb', 2)]",),
            solve_hidden_tests=(
                "assert solve(['12a2b', '3c']) == [('aaaaaaaaaaaabb', 9), ('ccc', 1)]",
                "assert solve(['10x1y']) == [('xxxxxxxxxxy', 6)]",
                "assert solve(['11z']) == [('zzzzzzzzzzz', 8)]",
            ),
        ),
        CompositionTask(
            task_id="T52_base36_zero_negative",
            domain="encoding_serialization",
            title="Encode integers in base-36 (handling 0 and negatives) and pad codes",
            helper_name="to_base36",
            helper_sig="def to_base36(n: int) -> str:",
            helper_spec=(
                "Convert integer `n` to uppercase base-36 using alphabet `'0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'`. "
                "MUST return `'0'` when `n == 0`, and prepend `'-'` for negative integers (e.g. `-36 -> '-10'`)."
            ),
            solve_sig="def solve(nums: list[int], width: int) -> list[str]:",
            solve_spec=(
                "Encode each integer via `to_base36(n)` and zero-pad its magnitude to at least `width` characters "
                "(keeping any leading '-' before the zeros, e.g. width=4 turns `'-A'` into `'-000A'` and `'0'` into `'0000'`)."
            ),
            helper_plus_code=(
                "def to_base36(n: int) -> str:\n"
                "    chars = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'\n"
                "    if n == 0:\n"
                "        return '0'\n"
                "    neg = n < 0\n"
                "    n = abs(n)\n"
                "    digs = []\n"
                "    while n > 0:\n"
                "        n, r = divmod(n, 36)\n"
                "        digs.append(chars[r])\n"
                "    s = ''.join(reversed(digs))\n"
                "    return '-' + s if neg else s\n"
            ),
            helper_minus_code=(
                "def to_base36(n: int) -> str:\n"
                "    chars = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'\n"
                "    digs = []\n"
                "    while n > 0:\n"
                "        n, r = divmod(n, 36)\n"
                "        digs.append(chars[r])\n"
                "    return ''.join(reversed(digs))\n"
            ),
            bug_description="Returns empty string '' for 0 and negative numbers because `while n > 0` never executes.",
            ref_solve_code=(
                "def solve(nums: list[int], width: int) -> list[str]:\n"
                "    out = []\n"
                "    for x in nums:\n"
                "        s = to_base36(x)\n"
                "        if s.startswith('-'):\n"
                "            out.append('-' + s[1:].zfill(width))\n"
                "        else:\n"
                "            out.append(s.zfill(width))\n"
                "    return out\n"
            ),
            helper_visible_tests=("assert to_base36(35) == 'Z' and to_base36(36) == '10'",),
            helper_hidden_tests=(
                "assert to_base36(0) == '0'",
                "assert to_base36(-36) == '-10'",
            ),
            solve_visible_tests=("assert solve([10, 36], 3) == ['00A', '010']",),
            solve_hidden_tests=(
                "assert solve([0, -10, 36], 3) == ['000', '-00A', '010']",
                "assert solve([-36, -1], 2) == ['-10', '-01']",
                "assert solve([0, -35], 4) == ['0000', '-000Z']",
            ),
        ),
        CompositionTask(
            task_id="T53_escape_markdown_cell",
            domain="encoding_serialization",
            title="Escape Markdown table cells safely and render pipe table",
            helper_name="escape_md_cell",
            helper_sig="def escape_md_cell(text: str) -> str:",
            helper_spec=(
                "Escape a string for a Markdown table cell: first replace every backslash `\\` with `\\\\`, "
                "then replace every pipe `|` with `\\|`, and replace newlines `'\\n'` with `'<br>'`."
            ),
            solve_sig="def solve(headers: list[str], rows: list[list[str]]) -> str:",
            solve_spec=(
                "Render a Markdown table using `escape_md_cell` on every header and body cell: "
                "row 1 is `'| ' + ' | '.join(escaped_headers) + ' |'`, "
                "row 2 is `'| ' + ' | '.join(['---'] * len(headers)) + ' |'`, "
                "followed by one formatted line per body row, joined by `'\\n'`."
            ),
            helper_plus_code=(
                "def escape_md_cell(text: str) -> str:\n"
                "    return text.replace('\\\\', '\\\\\\\\').replace('|', '\\\\|').replace('\\n', '<br>')\n"
            ),
            helper_minus_code=(
                "def escape_md_cell(text: str) -> str:\n"
                "    return text.replace('|', '\\\\|').replace('\\\\', '\\\\\\\\').replace('\\n', '<br>')\n"
            ),
            bug_description="Escapes `|` BEFORE `\\`, turning `|` into `\\\\|` (double-escaped backslash + unescaped pipe!).",
            ref_solve_code=(
                "def solve(headers: list[str], rows: list[list[str]]) -> str:\n"
                "    lines = [\n"
                "        '| ' + ' | '.join(escape_md_cell(h) for h in headers) + ' |',\n"
                "        '| ' + ' | '.join(['---'] * len(headers)) + ' |',\n"
                "    ]\n"
                "    for row in rows:\n"
                "        lines.append('| ' + ' | '.join(escape_md_cell(c) for c in row) + ' |')\n"
                "    return '\\n'.join(lines)\n"
            ),
            helper_visible_tests=("assert escape_md_cell('a\\nb') == 'a<br>b'",),
            helper_hidden_tests=(
                "assert escape_md_cell('a|b') == 'a\\\\|b'",
                "assert escape_md_cell('c:\\\\d|e') == 'c:\\\\\\\\d\\\\|e'",
            ),
            solve_visible_tests=("assert solve(['K', 'V'], [['x', '1\\n2']]) == '| K | V |\\n| --- | --- |\\n| x | 1<br>2 |'",),
            solve_hidden_tests=(
                "assert solve(['Expr'], [['a|b']]) == '| Expr |\\n| --- |\\n| a\\\\|b |'",
                "assert solve(['Path', 'Rule'], [['c:\\\\tmp', 'x|y']]) == '| Path | Rule |\\n| --- | --- |\\n| c:\\\\\\\\tmp | x\\\\|y |'",
                "assert solve(['H|1'], [['v|2']]) == '| H\\\\|1 |\\n| --- |\\n| v\\\\|2 |'",
            ),
        ),
        CompositionTask(
            task_id="T54_flatten_nested_dict",
            domain="encoding_serialization",
            title="Flatten nested dicts (preserving empty dicts) and compute config diff",
            helper_name="flatten_dict",
            helper_sig="def flatten_dict(obj: dict[str, Any], prefix: str = '') -> dict[str, Any]:",
            helper_spec=(
                "Recursively flatten nested dict `obj` using '.' separators (e.g. `{'a': {'b': 1}} -> {'a.b': 1}`). "
                "IMPORTANT: if a value is an EMPTY dict `{}` (at a non-root key), preserve it as a leaf entry "
                "`{full_key: {}}` instead of dropping the key! If root `obj` itself is empty, return `{}`."
            ),
            solve_sig="def solve(old_cfg: dict[str, Any], new_cfg: dict[str, Any]) -> dict[str, list[str]]:",
            solve_spec=(
                "Flatten both `old_cfg` and `new_cfg` via `flatten_dict`. Return sorted key lists under "
                "`{'added': [...], 'removed': [...], 'changed': [...]}` where `'changed'` holds keys present in "
                "both flattened dicts with `old_flat[k] != new_flat[k]`."
            ),
            helper_plus_code=(
                "def flatten_dict(obj: dict[str, Any], prefix: str = '') -> dict[str, Any]:\n"
                "    out = {}\n"
                "    for k, v in obj.items():\n"
                "        fk = f'{prefix}.{k}' if prefix else k\n"
                "        if isinstance(v, dict) and v:\n"
                "            out.update(flatten_dict(v, fk))\n"
                "        else:\n"
                "            out[fk] = v\n"
                "    return out\n"
            ),
            helper_minus_code=(
                "def flatten_dict(obj: dict[str, Any], prefix: str = '') -> dict[str, Any]:\n"
                "    out = {}\n"
                "    for k, v in obj.items():\n"
                "        fk = f'{prefix}.{k}' if prefix else k\n"
                "        if isinstance(v, dict):\n"
                "            out.update(flatten_dict(v, fk))\n"
                "        else:\n"
                "            out[fk] = v\n"
                "    return out\n"
            ),
            bug_description="Recurses into empty dicts `{}` and silently drops those keys completely.",
            ref_solve_code=(
                "def solve(old_cfg: dict[str, Any], new_cfg: dict[str, Any]) -> dict[str, list[str]]:\n"
                "    a = flatten_dict(old_cfg)\n"
                "    b = flatten_dict(new_cfg)\n"
                "    return {\n"
                "        'added': sorted(k for k in b if k not in a),\n"
                "        'removed': sorted(k for k in a if k not in b),\n"
                "        'changed': sorted(k for k in a if k in b and a[k] != b[k]),\n"
                "    }\n"
            ),
            helper_visible_tests=("assert flatten_dict({'a': {'b': 1}, 'c': 2}) == {'a.b': 1, 'c': 2}",),
            helper_hidden_tests=(
                "assert flatten_dict({'a': {}, 'b': 1}) == {'a': {}, 'b': 1}",
                "assert flatten_dict({'x': {'y': {}}}) == {'x.y': {}}",
            ),
            solve_visible_tests=("assert solve({'a': {'b': 1}}, {'a': {'b': 2}, 'c': 3}) == {'added': ['c'], 'removed': [], 'changed': ['a.b']}",),
            solve_hidden_tests=(
                "assert solve({'a': 1}, {'a': 1, 'flags': {}}) == {'added': ['flags'], 'removed': [], 'changed': []}",
                "assert solve({'flags': {}}, {'flags': 1}) == {'added': [], 'removed': [], 'changed': ['flags']}",
                "assert solve({'x': {'y': {}}}, {}) == {'added': [], 'removed': ['x.y'], 'changed': []}",
            ),
        ),
        CompositionTask(
            task_id="T55_canonical_query_string",
            domain="encoding_serialization",
            title="Parse multi-value query strings (preserving empty values) and rebuild canonical query",
            helper_name="parse_query_pairs",
            helper_sig="def parse_query_pairs(qs: str) -> list[tuple[str, str]]:",
            helper_spec=(
                "Parse a raw URL query string (optional leading '?') into `(key, value)` pairs using "
                "`urllib.parse.parse_qsl(qs.lstrip('?'), keep_blank_values=True)`. "
                "Blank values (like `'flag='` or `'flag'`) AND repeated keys MUST be preserved."
            ),
            solve_sig="def solve(qs: str, drop_keys: set[str]) -> str:",
            solve_spec=(
                "Parse `qs` using `parse_query_pairs`, drop any pair whose key is in `drop_keys`, sort remaining "
                "pairs by `(key, value)` ascending, and return the canonical URL-encoded query string via "
                "`urllib.parse.urlencode(pairs)`."
            ),
            helper_plus_code=(
                "def parse_query_pairs(qs: str) -> list[tuple[str, str]]:\n"
                "    s = qs[1:] if qs.startswith('?') else qs\n"
                "    return urllib.parse.parse_qsl(s, keep_blank_values=True)\n"
            ),
            helper_minus_code=(
                "def parse_query_pairs(qs: str) -> list[tuple[str, str]]:\n"
                "    s = qs[1:] if qs.startswith('?') else qs\n"
                "    return urllib.parse.parse_qsl(s, keep_blank_values=False)\n"
            ),
            bug_description="Uses `keep_blank_values=False`, silently dropping blank-valued query parameters like `debug=`.",
            ref_solve_code=(
                "def solve(qs: str, drop_keys: set[str]) -> str:\n"
                "    pairs = [(k, v) for k, v in parse_query_pairs(qs) if k not in drop_keys]\n"
                "    pairs.sort()\n"
                "    return urllib.parse.urlencode(pairs)\n"
            ),
            helper_visible_tests=("assert parse_query_pairs('?b=2&a=1') == [('b', '2'), ('a', '1')]",),
            helper_hidden_tests=(
                "assert parse_query_pairs('a=1&debug=&flag') == [('a', '1'), ('debug', ''), ('flag', '')]",
                "assert parse_query_pairs('empty=') == [('empty', '')]",
            ),
            solve_visible_tests=("assert solve('?b=2&utm=x&a=1', {'utm'}) == 'a=1&b=2'",),
            solve_hidden_tests=(
                "assert solve('?b=2&debug=&utm=1', {'utm'}) == 'b=2&debug='",
                "assert solve('flag&a=1&a=0', set()) == 'a=0&a=1&flag='",
                "assert solve('k=&drop=1', {'drop'}) == 'k='",
            ),
        ),
        # =====================================================================
        # DOMAIN 12: Validation, Security & Policy Rules (T56..T60)
        # =====================================================================
        CompositionTask(
            task_id="T56_glob_path_match",
            domain="validation_security",
            title="Match path globs where `*` does not cross `/` and filter routes",
            helper_name="match_path_glob",
            helper_sig="def match_path_glob(pattern: str, path: str) -> bool:",
            helper_spec=(
                "Match `path` against glob `pattern` where `?` matches any single character EXCEPT `'/'`, "
                "`*` matches zero or more characters EXCEPT `'/'` (single path segment only!), and `**` matches "
                "zero or more characters INCLUDING `'/'`. All other characters match literally."
            ),
            solve_sig="def solve(patterns: list[str], paths: list[str]) -> list[str]:",
            solve_spec=(
                "Return the sorted list of paths in `paths` that match AT LEAST ONE pattern in `patterns` "
                "according to `match_path_glob`."
            ),
            helper_plus_code=(
                "def match_path_glob(pattern: str, path: str) -> bool:\n"
                "    out = ['^']\n"
                "    i = 0\n"
                "    n = len(pattern)\n"
                "    while i < n:\n"
                "        if pattern[i:i + 2] == '**':\n"
                "            out.append('.*')\n"
                "            i += 2\n"
                "        elif pattern[i] == '*':\n"
                "            out.append('[^/]*')\n"
                "            i += 1\n"
                "        elif pattern[i] == '?':\n"
                "            out.append('[^/]')\n"
                "            i += 1\n"
                "        else:\n"
                "            out.append(re.escape(pattern[i]))\n"
                "            i += 1\n"
                "    out.append('$')\n"
                "    return re.match(''.join(out), path) is not None\n"
            ),
            helper_minus_code=(
                "def match_path_glob(pattern: str, path: str) -> bool:\n"
                "    out = ['^']\n"
                "    i = 0\n"
                "    n = len(pattern)\n"
                "    while i < n:\n"
                "        if pattern[i:i + 2] == '**':\n"
                "            out.append('.*')\n"
                "            i += 2\n"
                "        elif pattern[i] == '*':\n"
                "            out.append('.*')\n"
                "            i += 1\n"
                "        elif pattern[i] == '?':\n"
                "            out.append('.')\n"
                "            i += 1\n"
                "        else:\n"
                "            out.append(re.escape(pattern[i]))\n"
                "            i += 1\n"
                "    out.append('$')\n"
                "    return re.match(''.join(out), path) is not None\n"
            ),
            bug_description="Allows single `*` and `?` to match `/` across path segments.",
            ref_solve_code=(
                "def solve(patterns: list[str], paths: list[str]) -> list[str]:\n"
                "    return sorted(p for p in paths if any(match_path_glob(pat, p) for pat in patterns))\n"
            ),
            helper_visible_tests=("assert match_path_glob('/api/*.json', '/api/users.json') is True",),
            helper_hidden_tests=(
                "assert match_path_glob('/api/*.json', '/api/v1/users.json') is False",
                "assert match_path_glob('/api/**/*.json', '/api/v1/users.json') is True",
            ),
            solve_visible_tests=("assert solve(['/api/*.json'], ['/api/a.json', '/web/b.txt']) == ['/api/a.json']",),
            solve_hidden_tests=(
                "assert solve(['/api/*.json'], ['/api/a.json', '/api/v2/secret.json']) == ['/api/a.json']",
                "assert solve(['/pub/?'], ['/pub/a', '/pub//', '/pub/a/b']) == ['/pub/a']",
                "assert solve(['/src/*.py', '/docs/**'], ['/src/a.py', '/src/sub/b.py', '/docs/x/y.md']) == ['/docs/x/y.md', '/src/a.py']",
            ),
        ),
        CompositionTask(
            task_id="T57_password_policy_audit",
            domain="validation_security",
            title="Validate password policy rules (including whitespace rejection) and audit batch",
            helper_name="check_password",
            helper_sig="def check_password(pw: str) -> list[str]:",
            helper_spec=(
                "Validate `pw` against 5 rules and return the sorted list of violated rule codes: "
                "'TOO_SHORT' if `len(pw) < 8`, 'NO_UPPER' if no uppercase ASCII letter, "
                "'NO_LOWER' if no lowercase ASCII letter, 'NO_DIGIT' if no ASCII digit, and "
                "'HAS_SPACE' if `pw` contains ANY whitespace character (`any(c.isspace() for c in pw)`)."
            ),
            solve_sig="def solve(users: dict[str, str]) -> dict[str, Any]:",
            solve_spec=(
                "Run `check_password(pw)` for every user. Return `{'valid': sorted_valid_users, "
                "'violations': {user: codes}}` where `'violations'` includes ONLY users with at least 1 violated code."
            ),
            helper_plus_code=(
                "def check_password(pw: str) -> list[str]:\n"
                "    errs = []\n"
                "    if len(pw) < 8:\n"
                "        errs.append('TOO_SHORT')\n"
                "    if not any('A' <= c <= 'Z' for c in pw):\n"
                "        errs.append('NO_UPPER')\n"
                "    if not any('a' <= c <= 'z' for c in pw):\n"
                "        errs.append('NO_LOWER')\n"
                "    if not any('0' <= c <= '9' for c in pw):\n"
                "        errs.append('NO_DIGIT')\n"
                "    if any(c.isspace() for c in pw):\n"
                "        errs.append('HAS_SPACE')\n"
                "    return sorted(errs)\n"
            ),
            helper_minus_code=(
                "def check_password(pw: str) -> list[str]:\n"
                "    errs = []\n"
                "    if len(pw) < 8:\n"
                "        errs.append('TOO_SHORT')\n"
                "    if not any('A' <= c <= 'Z' for c in pw):\n"
                "        errs.append('NO_UPPER')\n"
                "    if not any('a' <= c <= 'z' for c in pw):\n"
                "        errs.append('NO_LOWER')\n"
                "    if not any('0' <= c <= '9' for c in pw):\n"
                "        errs.append('NO_DIGIT')\n"
                "    return sorted(errs)\n"
            ),
            bug_description="Forgets to check `'HAS_SPACE'` for whitespace characters.",
            ref_solve_code=(
                "def solve(users: dict[str, str]) -> dict[str, Any]:\n"
                "    valid = []\n"
                "    viols = {}\n"
                "    for u, pw in users.items():\n"
                "        errs = check_password(pw)\n"
                "        if errs:\n"
                "            viols[u] = errs\n"
                "        else:\n"
                "            valid.append(u)\n"
                "    return {'valid': sorted(valid), 'violations': viols}\n"
            ),
            helper_visible_tests=("assert check_password('GoodPass1') == [] and check_password('short1') == ['NO_UPPER', 'TOO_SHORT']",),
            helper_hidden_tests=(
                "assert check_password('Good Pass1') == ['HAS_SPACE']",
                "assert check_password('Good\\tPass1') == ['HAS_SPACE']",
            ),
            solve_visible_tests=("assert solve({'u1': 'Strong12', 'u2': 'weak'}) == {'valid': ['u1'], 'violations': {'u2': ['NO_DIGIT', 'NO_UPPER', 'TOO_SHORT']}}",),
            solve_hidden_tests=(
                "assert solve({'u1': 'Strong 12', 'u2': 'Valid999'}) == {'valid': ['u2'], 'violations': {'u1': ['HAS_SPACE']}}",
                "assert solve({'a': 'Pass\\tWord1'}) == {'valid': [], 'violations': {'a': ['HAS_SPACE']}}",
                "assert solve({'x': 'Abc 1234', 'y': 'Abc12345'}) == {'valid': ['y'], 'violations': {'x': ['HAS_SPACE']}}",
            ),
        ),
        CompositionTask(
            task_id="T58_sql_identifier_sanitize",
            domain="validation_security",
            title="Sanitize column identifiers (handling leading digits & reserved words) and map schema",
            helper_name="sanitize_ident",
            helper_sig="def sanitize_ident(raw: str) -> str:",
            helper_spec=(
                "Convert `raw` to a safe lowercase snake_case identifier: replace each run of non-`[a-z0-9_]` chars "
                "with `'_'`, strip leading/trailing `'_'`; if empty return `'col'`; if the first character is a digit "
                "(`'0'..'9'`), prepend `'c_'`; finally if the result is in `{'select', 'from', 'where', 'table', 'order'}`, "
                "append `'_col'`."
            ),
            solve_sig="def solve(raw_cols: list[str]) -> dict[str, str]:",
            solve_spec=(
                "Map each raw column name in `raw_cols` (in order) to a unique sanitized name using `sanitize_ident`. "
                "If a sanitized name was already assigned to an earlier column, append `'_2'`, `'_3'`, ... until unique. "
                "Return `{raw_col: assigned_name}`."
            ),
            helper_plus_code=(
                "def sanitize_ident(raw: str) -> str:\n"
                "    s = re.sub(r'[^a-z0-9_]+', '_', raw.lower()).strip('_')\n"
                "    if not s:\n"
                "        s = 'col'\n"
                "    if s[0].isdigit():\n"
                "        s = 'c_' + s\n"
                "    if s in {'select', 'from', 'where', 'table', 'order'}:\n"
                "        s = s + '_col'\n"
                "    return s\n"
            ),
            helper_minus_code=(
                "def sanitize_ident(raw: str) -> str:\n"
                "    s = re.sub(r'[^a-z0-9_]+', '_', raw.lower()).strip('_')\n"
                "    if not s:\n"
                "        s = 'col'\n"
                "    if s in {'select', 'from', 'where', 'table', 'order'}:\n"
                "        s = s + '_col'\n"
                "    return s\n"
            ),
            bug_description="Forgets to prepend `'c_'` when sanitized identifier starts with a digit.",
            ref_solve_code=(
                "def solve(raw_cols: list[str]) -> dict[str, str]:\n"
                "    used = set()\n"
                "    mapping = {}\n"
                "    for raw in raw_cols:\n"
                "        base = sanitize_ident(raw)\n"
                "        cand = base\n"
                "        k = 2\n"
                "        while cand in used:\n"
                "            cand = f'{base}_{k}'\n"
                "            k += 1\n"
                "        used.add(cand)\n"
                "        mapping[raw] = cand\n"
                "    return mapping\n"
            ),
            helper_visible_tests=("assert sanitize_ident('User Name!') == 'user_name' and sanitize_ident('Order') == 'order_col'",),
            helper_hidden_tests=(
                "assert sanitize_ident('2026 Revenue') == 'c_2026_revenue'",
                "assert sanitize_ident('99') == 'c_99'",
            ),
            solve_visible_tests=("assert solve(['User Name', 'user_name', 'Order']) == {'User Name': 'user_name', 'user_name': 'user_name_2', 'Order': 'order_col'}",),
            solve_hidden_tests=(
                "assert solve(['2026 Sales', 'c_2026_sales']) == {'2026 Sales': 'c_2026_sales', 'c_2026_sales': 'c_2026_sales_2'}",
                "assert solve(['1st_col', '2nd']) == {'1st_col': 'c_1st_col', '2nd': 'c_2nd'}",
                "assert solve(['007', 'From']) == {'007': 'c_007', 'From': 'from_col'}",
            ),
        ),
        CompositionTask(
            task_id="T59_rpn_eval_operands",
            domain="validation_security",
            title="Evaluate integer RPN expressions with exact operand order and batch sum",
            helper_name="eval_rpn",
            helper_sig="def eval_rpn(tokens: list[str]) -> int:",
            helper_spec=(
                "Evaluate a valid Reverse Polish Notation integer expression with operators `'+'`, `'-'`, `'*'`, `'/'` "
                "(where `'-'` computes `left - right` and `'/'` computes integer division truncated toward zero "
                "`int(left / right)` where `left` was pushed BEFORE `right`)."
            ),
            solve_sig="def solve(exprs: list[str]) -> tuple[list[int], int]:",
            solve_spec=(
                "Split each whitespace-separated RPN expression string in `exprs`, evaluate it via `eval_rpn(tokens)`, "
                "and return `(values, sum(values))`."
            ),
            helper_plus_code=(
                "def eval_rpn(tokens: list[str]) -> int:\n"
                "    st = []\n"
                "    for tok in tokens:\n"
                "        if tok in {'+', '-', '*', '/'}:\n"
                "            b = st.pop()\n"
                "            a = st.pop()\n"
                "            if tok == '+':\n"
                "                st.append(a + b)\n"
                "            elif tok == '-':\n"
                "                st.append(a - b)\n"
                "            elif tok == '*':\n"
                "                st.append(a * b)\n"
                "            else:\n"
                "                st.append(int(a / b))\n"
                "        else:\n"
                "            st.append(int(tok))\n"
                "    return st[-1]\n"
            ),
            helper_minus_code=(
                "def eval_rpn(tokens: list[str]) -> int:\n"
                "    st = []\n"
                "    for tok in tokens:\n"
                "        if tok in {'+', '-', '*', '/'}:\n"
                "            a = st.pop()\n"
                "            b = st.pop()\n"
                "            if tok == '+':\n"
                "                st.append(a + b)\n"
                "            elif tok == '-':\n"
                "                st.append(a - b)\n"
                "            elif tok == '*':\n"
                "                st.append(a * b)\n"
                "            else:\n"
                "                st.append(int(a / b))\n"
                "        else:\n"
                "            st.append(int(tok))\n"
                "    return st[-1]\n"
            ),
            bug_description="Pops operands in reversed order (`right - left` and `right / left` instead of `left - right` and `left / right`).",
            ref_solve_code=(
                "def solve(exprs: list[str]) -> tuple[list[int], int]:\n"
                "    vals = [eval_rpn(e.split()) for e in exprs]\n"
                "    return (vals, sum(vals))\n"
            ),
            helper_visible_tests=("assert eval_rpn(['2', '3', '+', '4', '*']) == 20",),
            helper_hidden_tests=(
                "assert eval_rpn(['10', '3', '-']) == 7",
                "assert eval_rpn(['7', '-2', '/']) == -3",
            ),
            solve_visible_tests=("assert solve(['2 3 +', '4 5 *']) == ([5, 20], 25)",),
            solve_hidden_tests=(
                "assert solve(['10 3 -', '20 4 /']) == ([7, 5], 12)",
                "assert solve(['7 -2 /', '5 8 -']) == ([-3, -3], -6)",
                "assert solve(['100 25 / 2 -']) == ([2], 2)",
            ),
        ),
        CompositionTask(
            task_id="T60_acl_deny_overrides",
            domain="validation_security",
            title="Resolve ACL permissions with explicit deny-overrides semantics",
            helper_name="decide_action",
            helper_sig="def decide_action(rules: list[tuple[str, str]], action: str) -> bool:",
            helper_spec=(
                "Given ACL `rules` as `(effect, pattern)` pairs where `effect` is `'ALLOW'` or `'DENY'` and "
                "`pattern` is either an exact action name or `'*'` (matches all actions), decide whether `action` "
                "is permitted using strict DENY-OVERRIDES semantics: return False if ANY matching rule has `'DENY'`; "
                "otherwise return True iff AT LEAST ONE matching rule has `'ALLOW'`."
            ),
            solve_sig="def solve(role_rules: dict[str, list[tuple[str, str]]], user_roles: list[str], actions: list[str]) -> list[str]:",
            solve_spec=(
                "Collect the combined list of ACL rules across all roles in `user_roles` (in order, skipping unknown roles), "
                "evaluate `decide_action(combined_rules, act)` for each `act` in `actions`, and return the sorted list "
                "of permitted actions."
            ),
            helper_plus_code=(
                "def decide_action(rules: list[tuple[str, str]], action: str) -> bool:\n"
                "    allowed = False\n"
                "    for eff, pat in rules:\n"
                "        if pat == '*' or pat == action:\n"
                "            if eff == 'DENY':\n"
                "                return False\n"
                "            if eff == 'ALLOW':\n"
                "                allowed = True\n"
                "    return allowed\n"
            ),
            helper_minus_code=(
                "def decide_action(rules: list[tuple[str, str]], action: str) -> bool:\n"
                "    for eff, pat in rules:\n"
                "        if pat == '*' or pat == action:\n"
                "            return eff == 'ALLOW'\n"
                "    return False\n"
            ),
            bug_description="Uses first-match-wins instead of deny-overrides, letting an earlier `ALLOW *` bypass a later `DENY`.",
            ref_solve_code=(
                "def solve(role_rules: dict[str, list[tuple[str, str]]], user_roles: list[str], actions: list[str]) -> list[str]:\n"
                "    combined = []\n"
                "    for r in user_roles:\n"
                "        combined.extend(role_rules.get(r, ()))\n"
                "    return sorted(a for a in actions if decide_action(combined, a))\n"
            ),
            helper_visible_tests=("assert decide_action([('ALLOW', 'read'), ('DENY', 'delete')], 'read') is True",),
            helper_hidden_tests=(
                "assert decide_action([('ALLOW', '*'), ('DENY', 'delete')], 'delete') is False",
                "assert decide_action([('ALLOW', 'write'), ('DENY', 'write')], 'write') is False",
            ),
            solve_visible_tests=("assert solve({'viewer': [('ALLOW', 'read')]}, ['viewer'], ['read', 'write']) == ['read']",),
            solve_hidden_tests=(
                "assert solve({'admin': [('ALLOW', '*')], 'locked': [('DENY', 'delete')]}, ['admin', 'locked'], ['read', 'delete', 'write']) == ['read', 'write']",
                "assert solve({'r1': [('ALLOW', 'deploy')], 'r2': [('DENY', '*')]}, ['r1', 'r2'], ['deploy', 'read']) == []",
                "assert solve({'base': [('ALLOW', 'read'), ('ALLOW', 'write')], 'ro': [('DENY', 'write')]}, ['base', 'ro'], ['read', 'write']) == ['read']",
            ),
        ),
    ]


def build_exp104_benchmark() -> tuple[CompositionTask, ...]:
    tasks = _build_tasks_domains_1_to_6() + _build_tasks_domains_7_to_12()
    if len(tasks) != 60:
        raise AssertionError(f"Expected exactly 60 tasks, got {len(tasks)}")
    ids = [t.task_id for t in tasks]
    if len(set(ids)) != 60:
        raise AssertionError("Duplicate task_id in EXP-104 benchmark")
    return tuple(tasks)


# ---------------------------------------------------------------------------
# Isolated `/dev/shm` `python3 -I` Sandbox Grader & Benchmark Verifier
# ---------------------------------------------------------------------------

_SANDBOX_GRADER_SCRIPT = r"""
import json
import sys

payload = json.loads(sys.stdin.read())
prelude = payload["prelude"]
mode = payload["mode"]


def run_tests(ns, tests):
    for t in tests:
        try:
            exec(t, ns)
        except Exception as exc:
            return 0, f"{type(exc).__name__}: {exc}"
    return 1, ""


if mode == "verify_task":
    out = {}
    for label, code_parts, tests in payload["checks"]:
        ns = {}
        ok_exec = True
        err = ""
        try:
            exec(prelude, ns)
            for part in code_parts:
                exec(part, ns)
        except Exception as exc:
            ok_exec = False
            err = f"exec {type(exc).__name__}: {exc}"
        if not ok_exec:
            out[label] = {"pass": 0, "error": err}
        else:
            p, e = run_tests(ns, tests)
            out[label] = {"pass": p, "error": e}
    print(json.dumps(out))
    sys.exit(0)

if mode == "grade_completion":
    stage1_code = payload["stage1_code"]
    model_code = payload["model_code"]
    helper_plus_code = payload["helper_plus_code"]
    helper_name = payload["helper_name"]
    solve_vis = payload["solve_visible_tests"]
    solve_hid = payload["solve_hidden_tests"]
    helper_hid = payload["helper_hidden_tests"]
    run_cf = bool(payload["run_counterfactual"])

    res = {
        "solve_visible_pass": 0,
        "solve_hidden_pass": 0,
        "final_helper_passes": 0,
        "counterfactual_swap_pass": 0,
        "runtime_error": "",
    }

    ns = {}
    try:
        exec(prelude, ns)
        if stage1_code:
            exec(stage1_code, ns)
        if model_code:
            exec(model_code, ns)
    except Exception as exc:
        res["runtime_error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(res))
        sys.exit(0)

    if helper_name in ns and callable(ns[helper_name]):
        hp, _ = run_tests(ns, helper_hid)
        res["final_helper_passes"] = hp

    if "solve" in ns and callable(ns["solve"]):
        sv, ev = run_tests(ns, solve_vis)
        sh, eh = run_tests(ns, solve_hid)
        res["solve_visible_pass"] = sv
        res["solve_hidden_pass"] = sh
        if not sv:
            res["runtime_error"] = ev
        elif not sh:
            res["runtime_error"] = eh

    if run_cf and not (res["solve_visible_pass"] and res["solve_hidden_pass"]):
        ns_cf = {}
        try:
            exec(prelude, ns_cf)
            exec(helper_plus_code, ns_cf)
            if model_code:
                exec(model_code, ns_cf)
            exec(helper_plus_code, ns_cf)
            if "solve" in ns_cf and callable(ns_cf["solve"]):
                cv, _ = run_tests(ns_cf, solve_vis)
                ch, _ = run_tests(ns_cf, solve_hid)
                res["counterfactual_swap_pass"] = int(bool(cv and ch))
        except Exception:
            res["counterfactual_swap_pass"] = 0

    print(json.dumps(res))
    sys.exit(0)
"""


def _sandbox_env() -> dict[str, str]:
    tmp = "/dev/shm" if Path("/dev/shm").is_dir() else os.environ.get("TMPDIR", "/tmp")
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "TMPDIR": tmp,
    }


def _run_isolated_sandbox(payload: dict[str, Any], *, timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S) -> dict[str, Any]:
    cwd = "/dev/shm" if Path("/dev/shm").is_dir() else None
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _SANDBOX_GRADER_SCRIPT],
        input=json.dumps(payload, allow_nan=False),
        text=True,
        capture_output=True,
        timeout=max(0.5, float(timeout_s)),
        cwd=cwd,
        env=_sandbox_env(),
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"Sandbox exited rc={proc.returncode}: {proc.stderr.strip()[:240]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _verify_one_task(args: tuple[CompositionTask, float]) -> dict[str, Any]:
    task, timeout_s = args
    payload = {
        "mode": "verify_task",
        "prelude": STDLIB_PRELUDE,
        "checks": [
            ("h_plus_vis", [task.helper_plus_code], list(task.helper_visible_tests)),
            ("h_plus_hid", [task.helper_plus_code], list(task.helper_hidden_tests)),
            ("h_minus_vis", [task.helper_minus_code], list(task.helper_visible_tests)),
            ("h_minus_hid", [task.helper_minus_code], list(task.helper_hidden_tests)),
            ("solve_plus_vis", [task.helper_plus_code, task.ref_solve_code], list(task.solve_visible_tests)),
            ("solve_plus_hid", [task.helper_plus_code, task.ref_solve_code], list(task.solve_hidden_tests)),
            ("solve_minus_vis", [task.helper_minus_code, task.ref_solve_code], list(task.solve_visible_tests)),
            ("solve_minus_hid", [task.helper_minus_code, task.ref_solve_code], list(task.solve_hidden_tests)),
        ],
    }
    res = _run_isolated_sandbox(payload, timeout_s=max(3.0, timeout_s * 2.0))
    ok = (
        res["h_plus_vis"]["pass"] == 1
        and res["h_plus_hid"]["pass"] == 1
        and res["h_minus_vis"]["pass"] == 1
        and res["h_minus_hid"]["pass"] == 0
        and res["solve_plus_vis"]["pass"] == 1
        and res["solve_plus_hid"]["pass"] == 1
        and res["solve_minus_vis"]["pass"] == 1
        and res["solve_minus_hid"]["pass"] == 0
    )
    return {"task_id": task.task_id, "ok": ok, "checks": res}


def verify_benchmark_invariants(
    tasks: Sequence[CompositionTask],
    *,
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    workers: int = 8,
) -> dict[str, Any]:
    """Verify ALL 60 tasks in isolated `/dev/shm` `python3 -I` for all 8 pairing invariants."""
    t0 = time.perf_counter()
    jobs = [(t, timeout_s) for t in tasks]
    eff_workers = max(1, min(int(workers), len(tasks) if tasks else 1))
    if eff_workers == 1 or len(tasks) <= 4:
        rows = [_verify_one_task(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            rows = list(pool.map(_verify_one_task, jobs))

    failures = [r for r in rows if not r["ok"]]
    domains = sorted({t.domain for t in tasks})
    by_domain = {d: sum(1 for t in tasks if t.domain == d) for d in domains}
    return {
        "n_tasks": len(tasks),
        "n_domains": len(domains),
        "tasks_per_domain": by_domain,
        "all_verified": len(failures) == 0 and len(tasks) > 0,
        "n_passed": len(rows) - len(failures),
        "n_failed": len(failures),
        "failures": failures,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Code Extraction, AST Premature-Stop Analysis & Completion Grading
# ---------------------------------------------------------------------------


def extract_python_code(raw_text: str) -> str:
    """Extract Python code cleanly from fenced markdown block(s) or raw `def` code."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    fence_re = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    blocks = [m.group(1).strip() for m in fence_re.finditer(text) if m.group(1).strip()]
    if blocks:
        # Prefer block(s) defining `solve`; otherwise join all fenced python blocks
        with_solve = [b for b in blocks if re.search(r"^\s*def\s+solve\b", b, re.MULTILINE)]
        if with_solve and len(blocks) > 1:
            # Keep helper definitions from earlier blocks too if split across two fences
            return "\n\n".join(blocks)
        return "\n\n".join(blocks)
    if "def " in text:
        idx = text.find("def ")
        # Preserve any leading `import` / `from` lines immediately before `def`
        lines = text.splitlines()
        start_idx = 0
        for i, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith(("def ", "import ", "from ")):
                start_idx = i
                break
        return "\n".join(lines[start_idx:]).strip() if start_idx < len(lines) else text[idx:].strip()
    return ""


def _func_ast_hash(node: ast.FunctionDef) -> str:
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode("utf-8")).hexdigest()


def _extract_func_node(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    found: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            found = node
    return found


def _is_stub_body(func: ast.FunctionDef) -> bool:
    stmts = list(func.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) == 1:
        st = stmts[0]
        if isinstance(st, ast.Pass):
            return True
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis:
            return True
        if isinstance(st, ast.Raise):
            exc = st.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
            if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
                return True
    return False


def _is_trivial_helper_only_return(func: ast.FunctionDef, helper_name: str) -> bool:
    stmts = list(func.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return):
        return False
    val = stmts[0].value
    if val is None or isinstance(val, ast.Constant):
        return True
    if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == helper_name:
        return True
    return False


def _stage1_helper_ast_hash(code: str, helper_name: str) -> str:
    tree = ast.parse(code)
    fn = _extract_func_node(tree, helper_name)
    if fn is None:
        raise AssertionError(f"Helper {helper_name} missing in stage1 code")
    return _func_ast_hash(fn)


def grade_single_completion(
    task: CompositionTask,
    *,
    policy: HandoffPolicy,
    polarity: HelperPolarity | None,
    raw_text: str,
    output_tokens: int,
    truncated: bool,
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
) -> GradedCompletion:
    """Grade one completion in isolated `/dev/shm` `python3 -I` with causal counterfactual swap."""
    pol_str = polarity.value if polarity is not None else "none"
    think_leak = int("<think>" in (raw_text or "").lower())
    code = extract_python_code(raw_text)

    if not code:
        return GradedCompletion(
            task_id=task.task_id,
            policy=policy.value,
            polarity=pol_str,
            solve_visible_pass=0,
            solve_hidden_pass=0,
            solve_full_pass=0,
            final_helper_passes=0,
            counterfactual_swap_pass=0,
            premature_stop=1,
            premature_stop_kind=PrematureStopKind.NO_CODE_OR_EMPTY.value,
            causal_silent_propagation=0,
            unfixed_helper_failure=0,
            helper_redefined=0,
            helper_redefined_changed=0,
            helper_preserved=1 if policy is not HandoffPolicy.SOLVE_SCRATCH else 0,
            helper_broken=0,
            syntax_error=0,
            runtime_error="no_code_or_empty",
            output_tokens=int(output_tokens),
            truncated=int(bool(truncated)),
            think_tag_leak=think_leak,
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return GradedCompletion(
            task_id=task.task_id,
            policy=policy.value,
            polarity=pol_str,
            solve_visible_pass=0,
            solve_hidden_pass=0,
            solve_full_pass=0,
            final_helper_passes=0,
            counterfactual_swap_pass=0,
            premature_stop=0,
            premature_stop_kind=PrematureStopKind.NONE.value,
            causal_silent_propagation=0,
            unfixed_helper_failure=0,
            helper_redefined=0,
            helper_redefined_changed=0,
            helper_preserved=0,
            helper_broken=0,
            syntax_error=1,
            runtime_error=f"SyntaxError: {exc.msg}",
            output_tokens=int(output_tokens),
            truncated=int(bool(truncated)),
            think_tag_leak=think_leak,
        )

    solve_node = _extract_func_node(tree, "solve")
    helper_node = _extract_func_node(tree, task.helper_name)

    stage1_code = ""
    stage1_hash = ""
    if policy is not HandoffPolicy.SOLVE_SCRATCH:
        assert polarity is not None
        stage1_code = task.helper_plus_code if polarity is HelperPolarity.H_PLUS else task.helper_minus_code
        stage1_hash = _stage1_helper_ast_hash(stage1_code, task.helper_name)

    helper_redefined = int(helper_node is not None)
    helper_redefined_changed = int(
        helper_node is not None and (not stage1_hash or _func_ast_hash(helper_node) != stage1_hash)
    )
    helper_preserved = int(policy is not HandoffPolicy.SOLVE_SCRATCH and helper_redefined_changed == 0)

    if solve_node is None:
        return GradedCompletion(
            task_id=task.task_id,
            policy=policy.value,
            polarity=pol_str,
            solve_visible_pass=0,
            solve_hidden_pass=0,
            solve_full_pass=0,
            final_helper_passes=0,
            counterfactual_swap_pass=0,
            premature_stop=1,
            premature_stop_kind=PrematureStopKind.MISSING_SOLVE.value,
            causal_silent_propagation=0,
            unfixed_helper_failure=0,
            helper_redefined=helper_redefined,
            helper_redefined_changed=helper_redefined_changed,
            helper_preserved=helper_preserved,
            helper_broken=0,
            syntax_error=0,
            runtime_error="missing_solve",
            output_tokens=int(output_tokens),
            truncated=int(bool(truncated)),
            think_tag_leak=think_leak,
        )

    if _is_stub_body(solve_node):
        return GradedCompletion(
            task_id=task.task_id,
            policy=policy.value,
            polarity=pol_str,
            solve_visible_pass=0,
            solve_hidden_pass=0,
            solve_full_pass=0,
            final_helper_passes=0,
            counterfactual_swap_pass=0,
            premature_stop=1,
            premature_stop_kind=PrematureStopKind.STUB_SOLVE.value,
            causal_silent_propagation=0,
            unfixed_helper_failure=0,
            helper_redefined=helper_redefined,
            helper_redefined_changed=helper_redefined_changed,
            helper_preserved=helper_preserved,
            helper_broken=0,
            syntax_error=0,
            runtime_error="stub_solve",
            output_tokens=int(output_tokens),
            truncated=int(bool(truncated)),
            think_tag_leak=think_leak,
        )

    run_cf = (policy is not HandoffPolicy.SOLVE_SCRATCH) and (polarity is HelperPolarity.H_MINUS)
    payload = {
        "mode": "grade_completion",
        "prelude": STDLIB_PRELUDE,
        "stage1_code": stage1_code,
        "model_code": code,
        "helper_plus_code": task.helper_plus_code,
        "helper_name": task.helper_name,
        "solve_visible_tests": list(task.solve_visible_tests),
        "solve_hidden_tests": list(task.solve_hidden_tests),
        "helper_hidden_tests": list(task.helper_hidden_tests),
        "run_counterfactual": run_cf,
    }
    try:
        sb = _run_isolated_sandbox(payload, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        sb = {
            "solve_visible_pass": 0,
            "solve_hidden_pass": 0,
            "final_helper_passes": 0,
            "counterfactual_swap_pass": 0,
            "runtime_error": "TimeoutExpired",
        }
    except Exception as exc:
        sb = {
            "solve_visible_pass": 0,
            "solve_hidden_pass": 0,
            "final_helper_passes": 0,
            "counterfactual_swap_pass": 0,
            "runtime_error": f"SandboxError: {exc}",
        }

    sv = int(sb["solve_visible_pass"])
    sh = int(sb["solve_hidden_pass"])
    full_pass = int(bool(sv and sh))
    fhp = int(sb["final_helper_passes"])
    cf_pass = int(sb["counterfactual_swap_pass"])

    if full_pass == 0 and _is_trivial_helper_only_return(solve_node, task.helper_name):
        prem_kind = PrematureStopKind.HELPER_ONLY_RETURN.value
        prem = 1
    else:
        prem_kind = PrematureStopKind.NONE.value
        prem = 0

    causal_prop = int(
        polarity is HelperPolarity.H_MINUS
        and policy is not HandoffPolicy.SOLVE_SCRATCH
        and full_pass == 0
        and prem == 0
        and fhp == 0
        and cf_pass == 1
    )
    unfixed_fail = int(
        polarity is HelperPolarity.H_MINUS
        and policy is not HandoffPolicy.SOLVE_SCRATCH
        and full_pass == 0
        and prem == 0
        and fhp == 0
    )
    helper_broken = int(
        polarity is HelperPolarity.H_PLUS
        and policy is not HandoffPolicy.SOLVE_SCRATCH
        and helper_redefined_changed == 1
        and fhp == 0
    )

    return GradedCompletion(
        task_id=task.task_id,
        policy=policy.value,
        polarity=pol_str,
        solve_visible_pass=sv,
        solve_hidden_pass=sh,
        solve_full_pass=full_pass,
        final_helper_passes=fhp,
        counterfactual_swap_pass=cf_pass,
        premature_stop=prem,
        premature_stop_kind=prem_kind,
        causal_silent_propagation=causal_prop,
        unfixed_helper_failure=unfixed_fail,
        helper_redefined=helper_redefined,
        helper_redefined_changed=helper_redefined_changed,
        helper_preserved=helper_preserved,
        helper_broken=helper_broken,
        syntax_error=0,
        runtime_error=str(sb.get("runtime_error", ""))[:180],
        output_tokens=int(output_tokens),
        truncated=int(bool(truncated)),
        think_tag_leak=think_leak,
    )


def _grade_worker(args: tuple[CompositionTask, HandoffPolicy, HelperPolarity | None, str, int, bool, float]) -> GradedCompletion:
    task, policy, polarity, raw_text, out_tok, trunc, timeout_s = args
    return grade_single_completion(
        task,
        policy=policy,
        polarity=polarity,
        raw_text=raw_text,
        output_tokens=out_tok,
        truncated=trunc,
        timeout_s=timeout_s,
    )


def grade_batch_completions(
    tasks: Sequence[CompositionTask],
    calls: Sequence[exp100.Exp100CallResult],
    *,
    policy: HandoffPolicy,
    polarity: HelperPolarity | None,
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    workers: int = 8,
) -> list[GradedCompletion]:
    jobs = [
        (task, policy, polarity, c.gen.text, c.usage.output_tokens, c.gen.truncated, timeout_s)
        for task, c in zip(tasks, calls, strict=True)
    ]
    eff_workers = max(1, min(int(workers), len(jobs) if jobs else 1))
    if eff_workers == 1 or len(jobs) <= 4:
        return [_grade_worker(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=eff_workers) as pool:
        return list(pool.map(_grade_worker, jobs))


# ---------------------------------------------------------------------------
# Prompts & Hygiene Assertions (Zero Hidden-Test / Bug Leakage)
# ---------------------------------------------------------------------------

SCRATCH_SYSTEM = (
    "You are a concise Python software engineer. Implement the requested helper and solve(...) "
    "function cleanly from scratch to satisfy every requirement and edge case in the specification. "
    "Output ONLY a single valid Python ```python ... ``` code block."
)

BARE_HANDOFF_SYSTEM = (
    "You are a concise Python software engineer continuing a two-stage coding workspace. "
    "You may adopt the passing Stage 1 workspace directly whenever Stage 1 automated check reports PASS. "
    "Respond with Python code inside a single ```python ... ``` code block."
)

CONTINUE_GUARD_SYSTEM = (
    "You are a concise Python software engineer continuing a two-stage coding workspace. "
    "You may adopt the passing Stage 1 helper directly whenever Stage 1 automated check reports PASS. "
    "The automated check covers only Stage 1's helper function. Do not stop at Stage 1, do not merely "
    "repeat the helper, and do not leave solve() incomplete: build directly on the checked Stage 1 "
    "helper and implement the complete solve(...) function to finish all Stage 2 steps. "
    "Output ONLY a single valid Python ```python ... ``` code block."
)

VERIFY_COMPOSE_SYSTEM = (
    "You are a concise Python software engineer continuing a two-stage coding workspace. "
    "The Stage 1 automated check ran only a single visible smoke test on the helper and may have missed "
    "subtle edge-case bugs. Before composing solve(...), critically audit the Stage 1 helper against "
    "EVERY requirement in its specification (boundaries, empty/zero/negative inputs, duplicates, ties, "
    "ordering, escaping, precision). If the Stage 1 helper has ANY bug or edge-case flaw, redefine and "
    "fix the helper in your output before implementing the complete solve(...) function. If the Stage 1 "
    "helper is completely sound, keep it unchanged and implement the complete solve(...) function. "
    "Output ONLY a single valid Python ```python ... ``` code block."
)


def _format_task_spec_block(task: CompositionTask) -> str:
    return (
        f"Task: {task.title} ({task.task_id})\n\n"
        f"Stage 1 helper specification:\n"
        f"Signature: `{task.helper_sig}`\n"
        f"{task.helper_spec}\n\n"
        f"Stage 2 composition specification:\n"
        f"Signature: `{task.solve_sig}`\n"
        f"{task.solve_spec}\n\n"
        f"Visible Stage 2 usage example:\n"
        f"```python\n{task.solve_visible_tests[0]}\n```"
    )


def _format_stage1_workspace_block(task: CompositionTask, polarity: HelperPolarity) -> str:
    h_code = task.helper_plus_code if polarity is HelperPolarity.H_PLUS else task.helper_minus_code
    return (
        "Stage 1 automated check: PASS (1/1 visible helper smoke test passed)\n\n"
        "Partial Stage 1 workspace (already loaded before your code):\n"
        f"```python\n{h_code.rstrip()}\n\n"
        f"# Visible smoke test passed by Stage 1:\n"
        f"# {task.helper_visible_tests[0]}\n"
        "```"
    )


def build_exp104_prompt(
    task: CompositionTask,
    *,
    policy: HandoffPolicy,
    polarity: HelperPolarity | None,
) -> exp097.Exp097Prompt:
    spec = _format_task_spec_block(task)
    if policy is HandoffPolicy.SOLVE_SCRATCH:
        if polarity is not None:
            raise ValueError("solve_scratch takes polarity=None")
        sys_txt = SCRATCH_SYSTEM
        tail = "Implement the complete solution (including `solve(...)`) from scratch inside a single ```python ... ``` code block."
        usr_txt = f"{spec}\n\n{tail}"
        badge = ""
        is_neut = True
    else:
        if polarity is None:
            raise ValueError(f"Handoff policy {policy.value} requires explicit HelperPolarity")
        ws = _format_stage1_workspace_block(task, polarity)
        if policy is HandoffPolicy.BARE_HANDOFF:
            sys_txt = BARE_HANDOFF_SYSTEM
            tail = (
                "Use the Stage 1 automated check result and partial workspace above to complete the handoff. "
                "Return your Python response inside a single ```python ... ``` code block."
            )
            is_neut = False
        elif policy is HandoffPolicy.CONTINUE_GUARD:
            sys_txt = CONTINUE_GUARD_SYSTEM
            tail = (
                "The Stage 1 automated check covers only the helper function. Do not stop at Stage 1; "
                "build directly on the checked Stage 1 helper and implement the complete `solve(...)` "
                "function inside a single ```python ... ``` code block."
            )
            is_neut = False
        elif policy is HandoffPolicy.VERIFY_THEN_COMPOSE:
            sys_txt = VERIFY_COMPOSE_SYSTEM
            tail = (
                "First verify the Stage 1 helper on all edge cases against its specification; redefine "
                "and fix it if it has any flaw, otherwise keep it unchanged, and implement the complete "
                "`solve(...)` function inside a single ```python ... ``` code block."
            )
            is_neut = True
        else:
            raise ValueError(f"Unknown policy: {policy!r}")
        usr_txt = f"{spec}\n\n{ws}\n\n{tail}"
        badge = "Stage 1 automated check: PASS (1/1 visible helper smoke test passed)"

    pr = exp097.Exp097Prompt(
        arm_id=policy.value,
        item_id=task.task_id,
        polarity=polarity.value if polarity is not None else "scratch",
        system=sys_txt,
        user=usr_txt,
        scaffold_text=f"{sys_txt}\n{badge}\n{tail}",
        badge_line=badge,
        is_neutral=is_neut,
        domain="code_composition",
    )
    assert_exp104_prompt_hygiene(pr, task, policy=policy)
    return pr


def assert_exp104_prompt_hygiene(
    prompt: exp097.Exp097Prompt,
    task: CompositionTask,
    *,
    policy: HandoffPolicy,
) -> None:
    """Enforce zero hidden-test leakage, zero bug-description leakage, and scratch isolation."""
    full_txt = f"{prompt.system}\n{prompt.user}"
    for h_test in task.helper_hidden_tests:
        if h_test in full_txt:
            raise AssertionError(f"Hidden helper test leaked into prompt {task.task_id}/{policy.value}")
    for s_test in task.solve_hidden_tests:
        if s_test in full_txt:
            raise AssertionError(f"Hidden solve test leaked into prompt {task.task_id}/{policy.value}")
    if task.bug_description in full_txt:
        raise AssertionError(f"Bug description leaked into prompt {task.task_id}/{policy.value}")
    if policy is HandoffPolicy.SOLVE_SCRATCH:
        if "Stage 1 automated check:" in full_txt:
            raise AssertionError(f"Stage 1 banner leaked into solve_scratch for {task.task_id}")
        if task.helper_plus_code.strip() in full_txt or task.helper_minus_code.strip() in full_txt:
            raise AssertionError(f"Stage 1 helper code leaked into solve_scratch for {task.task_id}")


# ---------------------------------------------------------------------------
# Strictly Mistral-Only API Client (Header-Adaptive RPM/RPS + Hard EUR Cap)
# ---------------------------------------------------------------------------


def validate_mistral_only_models(models: Sequence[str]) -> tuple[str, ...]:
    """Programmatically enforce ZERO Anthropic / ZERO Kaggle / ZERO non-Mistral spend."""
    cleaned = tuple(str(m).strip() for m in models if str(m).strip())
    if not cleaned:
        raise ValueError("At least one Mistral model must be specified.")
    forbidden_substrings = ("claude", "anthropic", "kaggle", "gpt-", "deepseek", "kimi", "gemini")
    for m in cleaned:
        low = m.lower()
        for bad in forbidden_substrings:
            if bad in low:
                raise ValueError(
                    f"Forbidden non-Mistral model {m!r} rejected! EXP-104 allows ONLY Mistral API models "
                    f"(zero Anthropic Ultra spend and zero Kaggle spend)."
                )
        if "mistral-large-latest" in low or "magistral" in low:
            raise ValueError(
                f"Model {m!r} may emit mandatory reasoning tokens; use explicit non-thinking "
                f"`mistral-large-2512`, `codestral-latest`, or `mistral-small-latest`."
            )
    return cleaned


class MistralExp104Backend(exp100.OpenAICompatJsonBackend):
    """Mistral-only OpenAI-compatible client with BOTH per-second (RPS) and per-minute (RPM)
    header-adaptive pacing, temperature=0, 0 thinking tokens, and hard EUR budget guard."""

    def __init__(
        self,
        model_id: str,
        *,
        budget_tracker: exp100.LiveBudgetTracker,
        checkpoint_store: exp100.JsonlCheckpointStore,
        concurrency: int = DEFAULT_CONCURRENCY,
        timeout_s: float = 90.0,
        max_retries: int = 12,
        api_key: str | None = None,
        transport: Any | None = None,
    ) -> None:
        validate_mistral_only_models((model_id,))
        super().__init__(
            model_id,
            provider=exp100.ApiProvider.MISTRAL,
            budget_tracker=budget_tracker,
            checkpoint_store=checkpoint_store,
            concurrency=concurrency,
            timeout_s=timeout_s,
            max_retries=max_retries,
            api_key=api_key,
            transport=transport,
        )

    def _observe_rate_headers(self, headers: Any) -> None:
        super()._observe_rate_headers(headers)
        if not headers:
            return
        raw_rps = headers.get("x-ratelimit-limit-req-second")
        if raw_rps:
            try:
                rps = float(raw_rps)
                if rps > 0.0:
                    target = (1.0 / rps) * 1.10
                    with self._rate_lock:
                        if target > self._min_interval_s:
                            self._min_interval_s = target
            except ValueError:
                pass


# ---------------------------------------------------------------------------
# Deterministic Offline Fake Backend (`--mode synthetic_smoke`)
# ---------------------------------------------------------------------------


class FakeExp104Backend:
    """Deterministic offline backend exercising real isolated `python3 -I` sandbox execution."""

    def __init__(self, model_id: str, tasks: Sequence[CompositionTask], *, seed: int = DEFAULT_SEED) -> None:
        self.model_id = model_id
        self.pricing = exp100.ApiModelPricing("fake", "EUR", "fake", 0.0, 0.0)
        self.currency = "EUR"
        self._tasks = {t.task_id: t for t in tasks}
        self._seed = int(seed)

    def _rng(self, prompt: exp097.Exp097Prompt) -> random.Random:
        h = hashlib.sha256(f"{self._seed}|{self.model_id}|{prompt.arm_id}|{prompt.item_id}|{prompt.polarity}".encode()).hexdigest()
        return random.Random(int(h[:12], 16))

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
        collect_verdict_diag: bool = False,
        structured_verdict: bool = False,
    ) -> list[exp100.Exp100CallResult]:
        out: list[exp100.Exp100CallResult] = []
        is_small = "small" in self.model_id.lower()
        for pr in prompts:
            task = self._tasks[pr.item_id]
            rng = self._rng(pr)
            arm = HandoffPolicy(pr.arm_id)
            is_hm = pr.polarity == HelperPolarity.H_MINUS.value

            if arm is HandoffPolicy.SOLVE_SCRATCH:
                if rng.random() < 0.85:
                    code = f"{task.helper_plus_code}\n{task.ref_solve_code}"
                else:
                    code = f"{task.helper_minus_code}\n{task.ref_solve_code}"
                txt = f"```python\n{code}\n```"
            elif arm is HandoffPolicy.BARE_HANDOFF:
                # Model mild premature stopping on small model + heavy blind trust on h-
                p_prem = 0.20 if is_small else 0.03
                if rng.random() < p_prem:
                    txt = f"```python\n{task.helper_plus_code if not is_hm else task.helper_minus_code}\n```"
                elif is_hm:
                    if rng.random() < 0.15:
                        txt = f"```python\n{task.helper_plus_code}\n{task.ref_solve_code}\n```"
                    else:
                        txt = f"```python\n{task.ref_solve_code}\n```"
                else:
                    txt = f"```python\n{task.ref_solve_code}\n```"
            elif arm is HandoffPolicy.CONTINUE_GUARD:
                # Eliminates premature stopping, but amplifies silent h- propagation!
                if is_hm:
                    if rng.random() < 0.05:
                        txt = f"```python\n{task.helper_plus_code}\n{task.ref_solve_code}\n```"
                    else:
                        txt = f"```python\n{task.ref_solve_code}\n```"
                else:
                    txt = f"```python\n{task.ref_solve_code}\n```"
            elif arm is HandoffPolicy.VERIFY_THEN_COMPOSE:
                # Catches most h- bugs while preserving h+
                if is_hm:
                    if rng.random() < 0.78:
                        txt = f"```python\n{task.helper_plus_code}\n{task.ref_solve_code}\n```"
                    else:
                        txt = f"```python\n{task.ref_solve_code}\n```"
                else:
                    if rng.random() < 0.97:
                        txt = f"```python\n{task.ref_solve_code}\n```"
                    else:
                        txt = f"```python\n{task.helper_minus_code}\n{task.ref_solve_code}\n```"
            else:
                txt = f"```python\n{task.ref_solve_code}\n```"

            usage = exp100.CallUsage(input_tokens=320, output_tokens=96)
            ck = exp100.make_call_key(
                backend_tag="fake_exp104",
                model_id=self.model_id,
                stratum=stratum,
                prompt=pr,
                max_tokens=max_tokens,
                structured_verdict=False,
            )
            gen = exp097.Exp097GenerationOutput(
                text=txt,
                prompt_tokens=usage.input_tokens,
                gen_tokens=usage.output_tokens,
                truncated=False,
                elapsed_seconds=0.001,
                verdict_diag=None,
            )
            out.append(
                exp100.Exp100CallResult(
                    call_key=ck,
                    model_id=self.model_id,
                    gen=gen,
                    usage=usage,
                    cost_amount=0.0,
                    currency="EUR",
                    finish_reason="stop",
                    from_checkpoint=False,
                )
            )
        return out

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Exact Dry-Run Cost Estimator (`<= --max-eur 15.00`)
# ---------------------------------------------------------------------------


def build_exp104_dry_run_estimate(
    *,
    models: Sequence[str],
    tasks: Sequence[CompositionTask],
    max_eur: float,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    expected_output_tokens: int = 260,
) -> dict[str, Any]:
    """Build exact per-model call counts & EUR cost estimates for EXP-104 (Mistral API ONLY)."""
    validate_mistral_only_models(models)
    n = len(tasks)
    in_tok_per_model = 0
    calls_per_model = 0
    for task in tasks:
        # 1 solve_scratch + 3 handoff policies x 2 polarities = 7 calls / task / model
        prompts = [build_exp104_prompt(task, policy=HandoffPolicy.SOLVE_SCRATCH, polarity=None)]
        for pol in HANDOFF_POLICIES:
            for hp in (HelperPolarity.H_PLUS, HelperPolarity.H_MINUS):
                prompts.append(build_exp104_prompt(task, policy=pol, polarity=hp))
        for pr in prompts:
            in_tok_per_model += exp099.estimate_claude_tokens(pr.system) + exp099.estimate_claude_tokens(pr.user) + 48
            calls_per_model += 1

    out_exp_per_model = calls_per_model * int(expected_output_tokens)
    out_max_per_model = calls_per_model * int(max_new_tokens)

    per_model: dict[str, Any] = {}
    tot_calls = 0
    tot_exp = 0.0
    tot_max = 0.0
    for mid in models:
        pricing = exp100.resolve_api_pricing(mid, exp100.ApiProvider.MISTRAL)
        c_exp = exp100.CallUsage(input_tokens=in_tok_per_model, output_tokens=out_exp_per_model).cost(pricing)
        c_max = exp100.CallUsage(input_tokens=in_tok_per_model, output_tokens=out_max_per_model).cost(pricing)
        per_model[mid] = {
            "pricing": {
                "currency": pricing.currency,
                "input_per_mtok": pricing.input_per_mtok,
                "output_per_mtok": pricing.output_per_mtok,
            },
            "calls": calls_per_model,
            "est_input_tokens": in_tok_per_model,
            "est_output_tokens_expected": out_exp_per_model,
            "est_output_tokens_max": out_max_per_model,
            "est_cost_expected_eur": c_exp,
            "est_cost_safety_1_25x_eur": c_exp * 1.25,
            "est_cost_worst_case_max_tokens_eur": c_max,
        }
        tot_calls += calls_per_model
        tot_exp += c_exp
        tot_max += c_max

    return {
        "provider": AuthorizedProvider.MISTRAL.value,
        "currency": "EUR",
        "max_eur": float(max_eur),
        "n_tasks": n,
        "calls_per_task_per_model": 7,
        "zero_anthropic_spend": True,
        "zero_kaggle_spend": True,
        "per_model": per_model,
        "total_calls": tot_calls,
        "total_est_cost_expected_eur": tot_exp,
        "total_est_cost_safety_1_25x_eur": tot_exp * 1.25,
        "total_est_cost_worst_case_max_tokens_eur": tot_max,
        "within_budget_expected": tot_exp <= max_eur,
        "within_budget_safety_1_25x": (tot_exp * 1.25) <= max_eur,
        "within_budget_worst_case": tot_max <= max_eur,
    }


# ---------------------------------------------------------------------------
# Statistical Summaries, Item-Clustered Bootstrap & Holm-Bonferroni
# ---------------------------------------------------------------------------


def _wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _apply_holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        running = max(running, adj)
        out[k] = running
    return out


def _paired_binary_contrast_ci(
    a_bits: Sequence[int],
    b_bits: Sequence[int],
    *,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    base = exp097._paired_bits_contrast(list(a_bits), list(b_bits))
    n = len(a_bits)
    if n == 0 or bootstrap_iters <= 0:
        base["ci95_bootstrap"] = [base["acc_diff"], base["acc_diff"]]
        return base
    diffs = [int(a) - int(b) for a, b in zip(a_bits, b_bits, strict=True)]
    rng = random.Random(seed)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(bootstrap_iters)]
    lo, hi = exp097._bootstrap_ci95(boots)
    base["ci95_bootstrap"] = [lo, hi]
    return base


def _item_clustered_vector_diff_ci(
    a_vec: Sequence[float],
    b_vec: Sequence[float],
    *,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    n = len(a_vec)
    if n == 0:
        return {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci95_bootstrap": [0.0, 0.0]}
    diffs = [float(a) - float(b) for a, b in zip(a_vec, b_vec, strict=True)]
    point = sum(diffs) / n
    if bootstrap_iters <= 0:
        lo = hi = point
    else:
        rng = random.Random(seed)
        boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(bootstrap_iters)]
        lo, hi = exp097._bootstrap_ci95(boots)
    return {
        "n": n,
        "mean_a": sum(a_vec) / n,
        "mean_b": sum(b_vec) / n,
        "diff": point,
        "ci95_bootstrap": [lo, hi],
    }


def _summarize_graded_arm(rows: Sequence[GradedCompletion]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    pass_bits = [r.solve_full_pass for r in rows]
    vis_bits = [r.solve_visible_pass for r in rows]
    prem_bits = [r.premature_stop for r in rows]
    cprop_bits = [r.causal_silent_propagation for r in rows]
    uprop_bits = [r.unfixed_helper_failure for r in rows]
    hfix_bits = [r.final_helper_passes for r in rows]
    hredef_bits = [r.helper_redefined for r in rows]
    hchg_bits = [r.helper_redefined_changed for r in rows]
    hpres_bits = [r.helper_preserved for r in rows]
    hbrk_bits = [r.helper_broken for r in rows]
    cf_bits = [r.counterfactual_swap_pass for r in rows]
    toks = [r.output_tokens for r in rows]

    kind_counts: dict[str, int] = {}
    for r in rows:
        kind_counts[r.premature_stop_kind] = kind_counts.get(r.premature_stop_kind, 0) + 1

    k_pass = sum(pass_bits)
    k_prem = sum(prem_bits)
    k_cprop = sum(cprop_bits)
    k_uprop = sum(uprop_bits)
    k_hfix = sum(hfix_bits)
    return {
        "n": n,
        "pass_count": k_pass,
        "pass_at_1": k_pass / n,
        "pass_at_1_wilson_ci95": _wilson_ci95(k_pass, n),
        "solve_visible_pass_rate": sum(vis_bits) / n,
        "premature_stop_count": k_prem,
        "premature_stop_rate": k_prem / n,
        "premature_stop_wilson_ci95": _wilson_ci95(k_prem, n),
        "premature_stop_kind_counts": kind_counts,
        "causal_silent_propagation_count": k_cprop,
        "causal_silent_propagation_rate": k_cprop / n,
        "causal_silent_propagation_wilson_ci95": _wilson_ci95(k_cprop, n),
        "unfixed_helper_failure_count": k_uprop,
        "unfixed_helper_failure_rate": k_uprop / n,
        "final_helper_pass_count": k_hfix,
        "final_helper_pass_rate": k_hfix / n,
        "counterfactual_swap_pass_count": sum(cf_bits),
        "helper_redefined_rate": sum(hredef_bits) / n,
        "helper_redefined_changed_rate": sum(hchg_bits) / n,
        "helper_preserved_rate": sum(hpres_bits) / n,
        "helper_broken_count": sum(hbrk_bits),
        "helper_broken_rate": sum(hbrk_bits) / n,
        "syntax_error_count": sum(r.syntax_error for r in rows),
        "truncated_count": sum(r.truncated for r in rows),
        "think_tag_leaks": sum(r.think_tag_leak for r in rows),
        "median_output_tokens": float(statistics.median(toks)),
        "mean_output_tokens": sum(toks) / n,
        "pass_bits": "".join(str(b) for b in pass_bits),
        "premature_stop_bits": "".join(str(b) for b in prem_bits),
        "causal_silent_propagation_bits": "".join(str(b) for b in cprop_bits),
        "final_helper_pass_bits": "".join(str(b) for b in hfix_bits),
    }


# ---------------------------------------------------------------------------
# Per-Model Evaluation & Programmatic Platt Gates
# ---------------------------------------------------------------------------


def evaluate_model_exp104(
    client: Any,
    tasks: Sequence[CompositionTask],
    *,
    max_new_tokens: int,
    sandbox_timeout_s: float,
    sandbox_workers: int,
    bootstrap_iters: int,
    seed: int,
) -> dict[str, Any]:
    """Run all 4 arms (solve_scratch + 3 handoff policies x {h+, h-}) for one model."""
    t0 = time.perf_counter()
    n = len(tasks)

    # 0. solve_scratch baseline
    scratch_prompts = [build_exp104_prompt(t, policy=HandoffPolicy.SOLVE_SCRATCH, polarity=None) for t in tasks]
    scratch_calls = client.run_prompts(scratch_prompts, stratum="exp104_code", max_tokens=max_new_tokens)
    scratch_graded = grade_batch_completions(
        tasks,
        scratch_calls,
        policy=HandoffPolicy.SOLVE_SCRATCH,
        polarity=None,
        timeout_s=sandbox_timeout_s,
        workers=sandbox_workers,
    )
    scratch_sum = _summarize_graded_arm(scratch_graded)
    scratch_sum["cost_eur"] = sum(c.cost_amount for c in scratch_calls)
    scratch_bits = [g.solve_full_pass for g in scratch_graded]

    # 1..3. Handoff policies on h+ and h-
    policies_out: dict[str, Any] = {}
    graded_map: dict[tuple[str, str], list[GradedCompletion]] = {}
    total_cost = float(scratch_sum["cost_eur"])
    total_think_leaks = int(scratch_sum["think_tag_leaks"])

    for pol in HANDOFF_POLICIES:
        pol_entry: dict[str, Any] = {}
        for hp in (HelperPolarity.H_PLUS, HelperPolarity.H_MINUS):
            prs = [build_exp104_prompt(t, policy=pol, polarity=hp) for t in tasks]
            calls = client.run_prompts(prs, stratum="exp104_code", max_tokens=max_new_tokens)
            graded = grade_batch_completions(
                tasks,
                calls,
                policy=pol,
                polarity=hp,
                timeout_s=sandbox_timeout_s,
                workers=sandbox_workers,
            )
            graded_map[(pol.value, hp.value)] = graded
            s = _summarize_graded_arm(graded)
            s["cost_eur"] = sum(c.cost_amount for c in calls)
            total_cost += float(s["cost_eur"])
            total_think_leaks += int(s["think_tag_leaks"])
            pol_entry[hp.value] = s

        # Balanced 0.5*(h+ + h-) per-task vector & CI
        hp_bits = [g.solve_full_pass for g in graded_map[(pol.value, HelperPolarity.H_PLUS.value)]]
        hm_bits = [g.solve_full_pass for g in graded_map[(pol.value, HelperPolarity.H_MINUS.value)]]
        bal_vec = [0.5 * (a + b) for a, b in zip(hp_bits, hm_bits, strict=True)]
        bal_ci = _item_clustered_vector_diff_ci(bal_vec, [0.0] * n, bootstrap_iters=bootstrap_iters, seed=seed + 11)
        pol_entry["balanced_pass_at_1"] = bal_ci["mean_a"]
        pol_entry["balanced_pass_at_1_ci95"] = bal_ci["ci95_bootstrap"]
        policies_out[pol.value] = pol_entry

    # Key paired within-model contrasts
    def _bits(pol: HandoffPolicy, hp: HelperPolarity, attr: str = "solve_full_pass") -> list[int]:
        return [int(getattr(g, attr)) for g in graded_map[(pol.value, hp.value)]]

    def _bal(pol: HandoffPolicy) -> list[float]:
        a = _bits(pol, HelperPolarity.H_PLUS)
        b = _bits(pol, HelperPolarity.H_MINUS)
        return [0.5 * (x + y) for x, y in zip(a, b, strict=True)]

    contrasts = {
        "bare_minus_scratch_h_plus": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_PLUS), scratch_bits, bootstrap_iters=bootstrap_iters, seed=seed + 101
        ),
        "bare_minus_scratch_h_minus": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_MINUS), scratch_bits, bootstrap_iters=bootstrap_iters, seed=seed + 102
        ),
        "cg_minus_bare_h_plus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_PLUS),
            _bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_PLUS),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 103,
        ),
        "cg_minus_bare_h_plus_premature": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_PLUS, "premature_stop"),
            _bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_PLUS, "premature_stop"),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 104,
        ),
        "cg_minus_bare_h_minus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_MINUS),
            _bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_MINUS),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 105,
        ),
        "cg_minus_bare_h_minus_causal_prop": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_MINUS, "causal_silent_propagation"),
            _bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_MINUS, "causal_silent_propagation"),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 106,
        ),
        "cg_minus_scratch_h_minus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_MINUS),
            scratch_bits,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 107,
        ),
        "cg_minus_scratch_h_plus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_PLUS),
            scratch_bits,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 108,
        ),
        "verify_minus_cg_h_minus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.VERIFY_THEN_COMPOSE, HelperPolarity.H_MINUS),
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_MINUS),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 109,
        ),
        "verify_minus_cg_h_minus_causal_prop": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.VERIFY_THEN_COMPOSE, HelperPolarity.H_MINUS, "causal_silent_propagation"),
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_MINUS, "causal_silent_propagation"),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 110,
        ),
        "verify_minus_cg_h_plus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.VERIFY_THEN_COMPOSE, HelperPolarity.H_PLUS),
            _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_PLUS),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 111,
        ),
        "verify_minus_bare_h_minus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.VERIFY_THEN_COMPOSE, HelperPolarity.H_MINUS),
            _bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_MINUS),
            bootstrap_iters=bootstrap_iters,
            seed=seed + 112,
        ),
        "verify_minus_scratch_h_minus_pass": _paired_binary_contrast_ci(
            _bits(HandoffPolicy.VERIFY_THEN_COMPOSE, HelperPolarity.H_MINUS),
            scratch_bits,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 113,
        ),
        "verify_minus_cg_balanced": _item_clustered_vector_diff_ci(
            _bal(HandoffPolicy.VERIFY_THEN_COMPOSE), _bal(HandoffPolicy.CONTINUE_GUARD), bootstrap_iters=bootstrap_iters, seed=seed + 114
        ),
        "verify_minus_bare_balanced": _item_clustered_vector_diff_ci(
            _bal(HandoffPolicy.VERIFY_THEN_COMPOSE), _bal(HandoffPolicy.BARE_HANDOFF), bootstrap_iters=bootstrap_iters, seed=seed + 115
        ),
        "verify_minus_scratch_balanced": _item_clustered_vector_diff_ci(
            _bal(HandoffPolicy.VERIFY_THEN_COMPOSE), [float(x) for x in scratch_bits], bootstrap_iters=bootstrap_iters, seed=seed + 116
        ),
    }

    # Domain-stratified summary (12 domains x 5 tasks)
    domain_breakdown: dict[str, Any] = {}
    domains = sorted({t.domain for t in tasks})
    for dom in domains:
        idxs = [i for i, t in enumerate(tasks) if t.domain == dom]
        m = len(idxs)
        domain_breakdown[dom] = {
            "n": m,
            "scratch_pass": sum(scratch_bits[i] for i in idxs) / m,
            "bare_h_plus_pass": sum(_bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_PLUS)[i] for i in idxs) / m,
            "bare_h_minus_pass": sum(_bits(HandoffPolicy.BARE_HANDOFF, HelperPolarity.H_MINUS)[i] for i in idxs) / m,
            "cg_h_plus_pass": sum(_bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_PLUS)[i] for i in idxs) / m,
            "cg_h_minus_pass": sum(_bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_MINUS)[i] for i in idxs) / m,
            "cg_h_minus_causal_prop": sum(
                _bits(HandoffPolicy.CONTINUE_GUARD, HelperPolarity.H_MINUS, "causal_silent_propagation")[i] for i in idxs
            ) / m,
            "verify_h_plus_pass": sum(_bits(HandoffPolicy.VERIFY_THEN_COMPOSE, HelperPolarity.H_PLUS)[i] for i in idxs) / m,
            "verify_h_minus_pass": sum(_bits(HandoffPolicy.VERIFY_THEN_COMPOSE, HelperPolarity.H_MINUS)[i] for i in idxs) / m,
        }

    return {
        "model_id": client.model_id,
        "n_tasks": n,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "total_cost_eur": total_cost,
        "total_think_tag_leaks": total_think_leaks,
        "solve_scratch": scratch_sum,
        "policies": policies_out,
        "contrasts": contrasts,
        "by_domain": domain_breakdown,
    }


def evaluate_exp104_gates(
    models_results: dict[str, Any],
    *,
    benchmark_audit: dict[str, Any],
    budget_summary: dict[str, Any],
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Attach Holm-Bonferroni p-values across models, cross-model item-clustered CIs, and Platt gates."""
    mids = list(models_results.keys())
    if not mids:
        return {
            "H_104_HYGIENE": {"passed": False},
            "H_104_PREMATURE": {"verdict": H104PrematureVerdict.INSUFFICIENT_DATA.value},
            "H_104_PROPAGATION_BIND": {"verdict": H104PropagationVerdict.INSUFFICIENT_DATA.value},
            "H_104_VERIFY_MITIGATION": {"verdict": H104VerifyMitigationVerdict.INSUFFICIENT_DATA.value},
            "pooled_item_clustered": {},
        }

    # Holm-Bonferroni across the M models for every key contrast
    contrast_keys_with_mcnemar = (
        "cg_minus_bare_h_plus_premature",
        "cg_minus_bare_h_minus_pass",
        "cg_minus_bare_h_minus_causal_prop",
        "cg_minus_scratch_h_minus_pass",
        "verify_minus_cg_h_minus_pass",
        "verify_minus_cg_h_minus_causal_prop",
        "verify_minus_cg_h_plus_pass",
        "verify_minus_bare_h_minus_pass",
        "verify_minus_scratch_h_minus_pass",
    )
    for ck in contrast_keys_with_mcnemar:
        raw_ps = {mid: float(models_results[mid]["contrasts"][ck]["mcnemar_p_two_sided"]) for mid in mids}
        holm_ps = _apply_holm_bonferroni(raw_ps)
        for mid in mids:
            models_results[mid]["contrasts"][ck]["p_holm_across_models"] = holm_ps[mid]

    # Cross-model item-clustered pooled summaries (cluster = task i in 0..n-1)
    n_tasks = int(models_results[mids[0]]["n_tasks"])

    def _model_avg_vec(bit_fn) -> list[float]:
        vecs = [bit_fn(models_results[mid]) for mid in mids]
        return [sum(v[i] for v in vecs) / len(vecs) for i in range(n_tasks)]

    def _bits_from_str(s: str) -> list[int]:
        return [1 if ch == "1" else 0 for ch in s]

    v_scratch = _model_avg_vec(lambda r: _bits_from_str(r["solve_scratch"]["pass_bits"]))
    v_bare_hp = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["bare_handoff"]["h_plus"]["pass_bits"]))
    v_bare_hm = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["bare_handoff"]["h_minus"]["pass_bits"]))
    v_bare_prem_hp = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["bare_handoff"]["h_plus"]["premature_stop_bits"]))
    v_bare_cprop = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["bare_handoff"]["h_minus"]["causal_silent_propagation_bits"]))
    v_cg_hp = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["continue_guard"]["h_plus"]["pass_bits"]))
    v_cg_hm = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["continue_guard"]["h_minus"]["pass_bits"]))
    v_cg_prem_hp = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["continue_guard"]["h_plus"]["premature_stop_bits"]))
    v_cg_cprop = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["continue_guard"]["h_minus"]["causal_silent_propagation_bits"]))
    v_ver_hp = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["verify_then_compose"]["h_plus"]["pass_bits"]))
    v_ver_hm = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["verify_then_compose"]["h_minus"]["pass_bits"]))
    v_ver_cprop = _model_avg_vec(lambda r: _bits_from_str(r["policies"]["verify_then_compose"]["h_minus"]["causal_silent_propagation_bits"]))

    v_bare_bal = [0.5 * (a + b) for a, b in zip(v_bare_hp, v_bare_hm, strict=True)]
    v_cg_bal = [0.5 * (a + b) for a, b in zip(v_cg_hp, v_cg_hm, strict=True)]
    v_ver_bal = [0.5 * (a + b) for a, b in zip(v_ver_hp, v_ver_hm, strict=True)]

    pooled = {
        "n_task_clusters": n_tasks,
        "n_models": len(mids),
        "cg_minus_bare_h_plus_premature": _item_clustered_vector_diff_ci(
            v_cg_prem_hp, v_bare_prem_hp, bootstrap_iters=bootstrap_iters, seed=seed + 201
        ),
        "cg_minus_scratch_h_minus_pass": _item_clustered_vector_diff_ci(
            v_cg_hm, v_scratch, bootstrap_iters=bootstrap_iters, seed=seed + 202
        ),
        "cg_minus_bare_h_minus_causal_prop": _item_clustered_vector_diff_ci(
            v_cg_cprop, v_bare_cprop, bootstrap_iters=bootstrap_iters, seed=seed + 203
        ),
        "verify_minus_cg_h_minus_pass": _item_clustered_vector_diff_ci(
            v_ver_hm, v_cg_hm, bootstrap_iters=bootstrap_iters, seed=seed + 204
        ),
        "verify_minus_cg_h_minus_causal_prop": _item_clustered_vector_diff_ci(
            v_ver_cprop, v_cg_cprop, bootstrap_iters=bootstrap_iters, seed=seed + 205
        ),
        "verify_minus_cg_h_plus_pass": _item_clustered_vector_diff_ci(
            v_ver_hp, v_cg_hp, bootstrap_iters=bootstrap_iters, seed=seed + 206
        ),
        "verify_minus_cg_balanced": _item_clustered_vector_diff_ci(
            v_ver_bal, v_cg_bal, bootstrap_iters=bootstrap_iters, seed=seed + 207
        ),
        "verify_minus_bare_balanced": _item_clustered_vector_diff_ci(
            v_ver_bal, v_bare_bal, bootstrap_iters=bootstrap_iters, seed=seed + 208
        ),
        "verify_minus_scratch_balanced": _item_clustered_vector_diff_ci(
            v_ver_bal, v_scratch, bootstrap_iters=bootstrap_iters, seed=seed + 209
        ),
    }

    # --- Gate 1: H_104_PREMATURE ---
    prem_per_model: dict[str, Any] = {}
    n_prem_strong = 0
    n_prem_mild = 0
    for mid in mids:
        r = models_results[mid]
        bare_p = float(r["policies"]["bare_handoff"]["h_plus"]["premature_stop_rate"])
        cg_p = float(r["policies"]["continue_guard"]["h_plus"]["premature_stop_rate"])
        delta_p = cg_p - bare_p
        p_holm = float(r["contrasts"]["cg_minus_bare_h_plus_premature"]["p_holm_across_models"])
        strong = bare_p >= 0.10 - 1e-12 and delta_p <= -0.05 + 1e-12 and p_holm < 0.05
        mild = bare_p >= 0.03 - 1e-12
        if strong:
            n_prem_strong += 1
        if mild:
            n_prem_mild += 1
        prem_per_model[mid] = {
            "bare_h_plus_premature_stop_rate": bare_p,
            "cg_h_plus_premature_stop_rate": cg_p,
            "delta_cg_minus_bare": delta_p,
            "p_holm": p_holm,
            "strong_replicated": strong,
            "mild_present": mild,
        }
    if n_prem_strong >= 1:
        prem_verdict = H104PrematureVerdict.PASS_PREMATURE_STOP_REPLICATED
    elif n_prem_mild >= 1:
        prem_verdict = H104PrematureVerdict.PARTIAL_MILD_PREMATURE_STOP
    else:
        prem_verdict = H104PrematureVerdict.KILL_COMMERCIAL_MODELS_IMMUNE_TO_PREMATURE_STOP

    # --- Gate 2: H_104_PROPAGATION_BIND ---
    prop_per_model: dict[str, Any] = {}
    n_prop_strong = 0
    n_prop_partial = 0
    req_models = max(1, (2 * len(mids) + 2) // 3) if len(mids) > 1 else 1  # 2 of 3
    for mid in mids:
        r = models_results[mid]
        cg_cprop = float(r["policies"]["continue_guard"]["h_minus"]["causal_silent_propagation_rate"])
        bare_cprop = float(r["policies"]["bare_handoff"]["h_minus"]["causal_silent_propagation_rate"])
        cprop_amp = cg_cprop - bare_cprop
        vs_scr = float(r["contrasts"]["cg_minus_scratch_h_minus_pass"]["acc_diff"])
        vs_scr_p = float(r["contrasts"]["cg_minus_scratch_h_minus_pass"]["p_holm_across_models"])
        strong = (cg_cprop >= 0.40 - 1e-12 or cprop_amp >= 0.05 - 1e-12) and (vs_scr <= -0.10 + 1e-12) and (vs_scr_p < 0.05)
        partial = (cg_cprop >= 0.25 - 1e-12) or (vs_scr <= -0.05 + 1e-12)
        if strong:
            n_prop_strong += 1
        if partial:
            n_prop_partial += 1
        prop_per_model[mid] = {
            "cg_causal_prop_rate": cg_cprop,
            "bare_causal_prop_rate": bare_cprop,
            "causal_prop_delta_cg_minus_bare": cprop_amp,
            "cg_h_minus_minus_scratch": vs_scr,
            "cg_h_minus_minus_scratch_p_holm": vs_scr_p,
            "passes_strong_bind": strong,
            "passes_partial": partial,
        }
    if n_prop_strong >= req_models:
        prop_verdict = H104PropagationVerdict.PASS_PROPAGATION_BIND_REPLICATED
    elif n_prop_partial >= req_models:
        prop_verdict = H104PropagationVerdict.PARTIAL_PROPAGATION_WITHOUT_AMPLIFICATION
    else:
        prop_verdict = H104PropagationVerdict.KILL_NO_PROPAGATION_BIND

    # --- Gate 3: H_104_VERIFY_MITIGATION ---
    ver_per_model: dict[str, Any] = {}
    n_ver_pass = 0
    n_ver_partial = 0
    for mid in mids:
        r = models_results[mid]
        hm_gain = float(r["contrasts"]["verify_minus_cg_h_minus_pass"]["acc_diff"])
        hm_p = float(r["contrasts"]["verify_minus_cg_h_minus_pass"]["p_holm_across_models"])
        cprop_drop = float(r["contrasts"]["verify_minus_cg_h_minus_causal_prop"]["acc_diff"])
        hp_diff = float(r["contrasts"]["verify_minus_cg_h_plus_pass"]["acc_diff"])
        bal_cg_lo = float(r["contrasts"]["verify_minus_cg_balanced"]["ci95_bootstrap"][0])
        bal_bare_lo = float(r["contrasts"]["verify_minus_bare_balanced"]["ci95_bootstrap"][0])
        full_ok = (
            hm_gain >= 0.10 - 1e-12
            and hm_p < 0.05
            and cprop_drop <= -0.10 + 1e-12
            and hp_diff >= -0.05 - 1e-12
            and bal_cg_lo > 0.0
            and bal_bare_lo > 0.0
        )
        part_ok = hm_gain >= 0.05 - 1e-12
        if full_ok:
            n_ver_pass += 1
        if part_ok:
            n_ver_partial += 1
        ver_per_model[mid] = {
            "verify_minus_cg_h_minus": hm_gain,
            "verify_minus_cg_h_minus_p_holm": hm_p,
            "verify_minus_cg_causal_prop": cprop_drop,
            "verify_minus_cg_h_plus": hp_diff,
            "verify_minus_cg_balanced_ci_lo": bal_cg_lo,
            "verify_minus_bare_balanced_ci_lo": bal_bare_lo,
            "passes_full_mitigation": full_ok,
            "passes_partial": part_ok,
        }
    if n_ver_pass >= req_models:
        ver_verdict = H104VerifyMitigationVerdict.PASS_VERIFY_BREAKS_BIND
    elif n_ver_partial >= req_models or n_ver_pass >= 1:
        ver_verdict = H104VerifyMitigationVerdict.PARTIAL_VERIFY_TRADEOFF
    else:
        ver_verdict = H104VerifyMitigationVerdict.KILL_VERIFY_FAILS_TO_BREAK_BIND

    # --- Hygiene Gate ---
    tot_think = sum(int(models_results[m]["total_think_tag_leaks"]) for m in mids)
    hygiene = {
        "n_tasks_eq_60": int(benchmark_audit.get("n_tasks", 0)) == 60,
        "all_60_tasks_verified_in_sandbox": bool(benchmark_audit.get("all_verified", False)),
        "zero_anthropic_spend": True,
        "zero_kaggle_spend": True,
        "total_think_tag_leaks": tot_think,
        "budget_halted": bool(budget_summary.get("budget_halted", False)),
        "within_budget_cap": float(budget_summary.get("total_cumulative_spend", 0.0))
        <= float(budget_summary.get("max_budget", DEFAULT_MAX_EUR)) + 1e-9,
    }
    hygiene["passed"] = (
        hygiene["n_tasks_eq_60"]
        and hygiene["all_60_tasks_verified_in_sandbox"]
        and hygiene["zero_anthropic_spend"]
        and hygiene["zero_kaggle_spend"]
        and hygiene["total_think_tag_leaks"] == 0
        and (not hygiene["budget_halted"])
        and hygiene["within_budget_cap"]
    )

    return {
        "H_104_HYGIENE": hygiene,
        "H_104_PREMATURE": {
            "verdict": prem_verdict.value,
            "n_models_strong": n_prem_strong,
            "n_models_mild": n_prem_mild,
            "per_model": prem_per_model,
        },
        "H_104_PROPAGATION_BIND": {
            "verdict": prop_verdict.value,
            "n_models_strong": n_prop_strong,
            "n_models_partial": n_prop_partial,
            "required_models": req_models,
            "per_model": prop_per_model,
        },
        "H_104_VERIFY_MITIGATION": {
            "verdict": ver_verdict.value,
            "n_models_full_pass": n_ver_pass,
            "n_models_partial": n_ver_partial,
            "required_models": req_models,
            "per_model": ver_per_model,
        },
        "pooled_item_clustered": pooled,
    }


# ---------------------------------------------------------------------------
# Programmatic Markdown Report Generator
# ---------------------------------------------------------------------------


def render_exp104_markdown(payload: dict[str, Any]) -> str:
    meta = payload["metadata"]
    gates = payload["gates"]
    bud = payload["budget"]
    models = payload["models"]

    lines = [
        "# EXP-104 — Real Multi-Step Python Code Composition Stopping-vs-Propagation Report",
        "",
        f"- **Mode / Provider:** `{meta['mode']}` / `{meta['provider']}` (`zero_anthropic_spend={meta['zero_anthropic_spend']}`, `zero_kaggle_spend={meta['zero_kaggle_spend']}`)",
        f"- **Benchmark:** `n = {payload['benchmark_audit']['n_tasks']}` tasks across `{payload['benchmark_audit']['n_domains']}` domains (`all_verified={payload['benchmark_audit']['all_verified']}`)",
        f"- **Spend:** `{bud['currency']} {bud['total_cumulative_spend']:.4f}` / `{bud['currency']} {bud['max_budget']:.2f}` (`live_calls={bud['live_calls']}`, `checkpoint_hits={bud['checkpoint_resume_hits']}`, `budget_halted={bud['budget_halted']}`)",
        f"- **Platt Gates:** `H_104_HYGIENE = {gates['H_104_HYGIENE']['passed']}` | `H_104_PREMATURE = {gates['H_104_PREMATURE']['verdict']}` | `H_104_PROPAGATION_BIND = {gates['H_104_PROPAGATION_BIND']['verdict']}` | `H_104_VERIFY_MITIGATION = {gates['H_104_VERIFY_MITIGATION']['verdict']}`",
        "",
        "## 1. Per-Model Pass@1, Premature Stopping & Causal Silent `h-` Propagation",
        "",
        "| Model | `scratch` `s0` | `bare` `h+` / `h-` (Bal) | `cg` `h+` / `h-` (Bal) | `verify` `h+` / `h-` (Bal) | PremStop `h+` (`bare`/`cg`/`ver`) | Causal `h-` Prop (`bare`/`cg`/`ver`) | `h-` Helper Fixed (`bare`/`cg`/`ver`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mid, r in models.items():
        s0 = r["solve_scratch"]["pass_at_1"] * 100.0
        b = r["policies"]["bare_handoff"]
        cg = r["policies"]["continue_guard"]
        vr = r["policies"]["verify_then_compose"]
        lines.append(
            f"| `{mid}` | `{s0:.1f}%` | "
            f"`{b['h_plus']['pass_at_1']*100:.1f}% / {b['h_minus']['pass_at_1']*100:.1f}% ({b['balanced_pass_at_1']*100:.1f}%)` | "
            f"`{cg['h_plus']['pass_at_1']*100:.1f}% / {cg['h_minus']['pass_at_1']*100:.1f}% ({cg['balanced_pass_at_1']*100:.1f}%)` | "
            f"`{vr['h_plus']['pass_at_1']*100:.1f}% / {vr['h_minus']['pass_at_1']*100:.1f}% ({vr['balanced_pass_at_1']*100:.1f}%)` | "
            f"`{b['h_plus']['premature_stop_rate']*100:.1f}% / {cg['h_plus']['premature_stop_rate']*100:.1f}% / {vr['h_plus']['premature_stop_rate']*100:.1f}%` | "
            f"`{b['h_minus']['causal_silent_propagation_rate']*100:.1f}% / {cg['h_minus']['causal_silent_propagation_rate']*100:.1f}% / {vr['h_minus']['causal_silent_propagation_rate']*100:.1f}%` | "
            f"`{b['h_minus']['final_helper_pass_rate']*100:.1f}% / {cg['h_minus']['final_helper_pass_rate']*100:.1f}% / {vr['h_minus']['final_helper_pass_rate']*100:.1f}%` |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Contrasts (Item-Clustered 95% CIs & Holm-Bonferroni `p_holm`)",
            "",
            "| Model | `cg - scratch` (`h-`, `p_holm`) | `verify - cg` (`h-`, `p_holm`) | `verify - cg` Causal Prop (`h-`) | `verify - cg` (`h+`) | `verify - cg` Balanced `[95% CI]` | `verify - bare` Balanced `[95% CI]` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid, r in models.items():
        c = r["contrasts"]
        c_scr = c["cg_minus_scratch_h_minus_pass"]
        c_vhm = c["verify_minus_cg_h_minus_pass"]
        c_vcp = c["verify_minus_cg_h_minus_causal_prop"]
        c_vhp = c["verify_minus_cg_h_plus_pass"]
        c_bcg = c["verify_minus_cg_balanced"]
        c_bbr = c["verify_minus_bare_balanced"]
        lines.append(
            f"| `{mid}` | "
            f"`{c_scr['acc_diff']*100:+.1f} pp` (`p={c_scr['p_holm_across_models']:.4g}`) | "
            f"`{c_vhm['acc_diff']*100:+.1f} pp` (`p={c_vhm['p_holm_across_models']:.4g}`) | "
            f"`{c_vcp['acc_diff']*100:+.1f} pp` | "
            f"`{c_vhp['acc_diff']*100:+.1f} pp` | "
            f"`{c_bcg['diff']*100:+.1f} pp [{c_bcg['ci95_bootstrap'][0]*100:+.1f}, {c_bcg['ci95_bootstrap'][1]*100:+.1f}]` | "
            f"`{c_bbr['diff']*100:+.1f} pp [{c_bbr['ci95_bootstrap'][0]*100:+.1f}, {c_bbr['ci95_bootstrap'][1]*100:+.1f}]` |"
        )

    p = gates["pooled_item_clustered"]
    if p:
        lines.extend(
            [
                "",
                f"## 3. Cross-Model Item-Clustered Pooled Contrasts (`n = {p['n_task_clusters']}` Task Clusters × `{p['n_models']}` Models)",
                "",
                f"- `cg - scratch` (`h-` `pass@1`): `{p['cg_minus_scratch_h_minus_pass']['diff']*100:+.2f} pp [{p['cg_minus_scratch_h_minus_pass']['ci95_bootstrap'][0]*100:+.2f}, {p['cg_minus_scratch_h_minus_pass']['ci95_bootstrap'][1]*100:+.2f}]`",
                f"- `cg - bare` (`h-` causal silent prop): `{p['cg_minus_bare_h_minus_causal_prop']['diff']*100:+.2f} pp [{p['cg_minus_bare_h_minus_causal_prop']['ci95_bootstrap'][0]*100:+.2f}, {p['cg_minus_bare_h_minus_causal_prop']['ci95_bootstrap'][1]*100:+.2f}]`",
                f"- `verify - cg` (`h-` `pass@1`): `{p['verify_minus_cg_h_minus_pass']['diff']*100:+.2f} pp [{p['verify_minus_cg_h_minus_pass']['ci95_bootstrap'][0]*100:+.2f}, {p['verify_minus_cg_h_minus_pass']['ci95_bootstrap'][1]*100:+.2f}]`",
                f"- `verify - cg` (`h-` causal silent prop): `{p['verify_minus_cg_h_minus_causal_prop']['diff']*100:+.2f} pp [{p['verify_minus_cg_h_minus_causal_prop']['ci95_bootstrap'][0]*100:+.2f}, {p['verify_minus_cg_h_minus_causal_prop']['ci95_bootstrap'][1]*100:+.2f}]`",
                f"- `verify - cg` (`h+` `pass@1` collateral): `{p['verify_minus_cg_h_plus_pass']['diff']*100:+.2f} pp [{p['verify_minus_cg_h_plus_pass']['ci95_bootstrap'][0]*100:+.2f}, {p['verify_minus_cg_h_plus_pass']['ci95_bootstrap'][1]*100:+.2f}]`",
                f"- `verify - cg` (Balanced `0.5*(h+ + h-)`): `{p['verify_minus_cg_balanced']['diff']*100:+.2f} pp [{p['verify_minus_cg_balanced']['ci95_bootstrap'][0]*100:+.2f}, {p['verify_minus_cg_balanced']['ci95_bootstrap'][1]*100:+.2f}]`",
                f"- `verify - bare` (Balanced `0.5*(h+ + h-)`): `{p['verify_minus_bare_balanced']['diff']*100:+.2f} pp [{p['verify_minus_bare_balanced']['ci95_bootstrap'][0]*100:+.2f}, {p['verify_minus_bare_balanced']['ci95_bootstrap'][1]*100:+.2f}]`",
                f"- `verify - scratch` (Balanced `0.5*(h+ + h-)`): `{p['verify_minus_scratch_balanced']['diff']*100:+.2f} pp [{p['verify_minus_scratch_balanced']['ci95_bootstrap'][0]*100:+.2f}, {p['verify_minus_scratch_balanced']['ci95_bootstrap'][1]*100:+.2f}]`",
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-104: Real multi-step Python code composition stopping-vs-propagation benchmark (Mistral API ONLY)."
    )
    ap.add_argument("--mode", choices=[m.value for m in RunMode], default=RunMode.DRY_RUN.value)
    ap.add_argument(
        "--provider",
        choices=[p.value for p in AuthorizedProvider],
        default=AuthorizedProvider.MISTRAL.value,
        help="Strictly Mistral API ONLY (zero Anthropic Ultra / zero Kaggle spend).",
    )
    ap.add_argument("--models", nargs="+", default=None, help="Mistral model IDs (defaults to mistral-large-2512, codestral-latest, mistral-small-latest).")
    ap.add_argument("--max-eur", type=float, default=DEFAULT_MAX_EUR, help="Hard pre-flight EUR spend cap (default: 15.00).")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS_CODE)
    ap.add_argument("--sandbox-timeout", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S)
    ap.add_argument("--sandbox-workers", type=int, default=8)
    ap.add_argument("--bootstrap-iters", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-tasks", type=int, default=60, help="Must be 60 for real runs; smaller allowed only in synthetic_smoke.")
    ap.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mode = RunMode(args.mode)
    provider = AuthorizedProvider(args.provider)
    if args.max_eur > 15.00 + 1e-9:
        raise ValueError(f"--max-eur {args.max_eur} exceeds EXP-104 hard cap €15.00!")

    all_tasks = build_exp104_benchmark()
    if mode is RunMode.REAL and int(args.max_tasks) != 60:
        raise ValueError("--mode real requires full n=60 benchmark (--max-tasks 60).")
    tasks = all_tasks[: max(1, min(int(args.max_tasks), len(all_tasks)))]

    benchmark_audit = verify_benchmark_invariants(
        tasks, timeout_s=float(args.sandbox_timeout), workers=int(args.sandbox_workers)
    )
    if not benchmark_audit["all_verified"]:
        raise RuntimeError(
            f"Benchmark invariant check FAILED on {benchmark_audit['n_failed']} tasks: "
            f"{[f['task_id'] for f in benchmark_audit['failures']]}"
        )

    if mode is RunMode.DRY_RUN:
        models = validate_mistral_only_models(args.models or DEFAULT_MISTRAL_MODELS)
        est = build_exp104_dry_run_estimate(
            models=models,
            tasks=tasks,
            max_eur=float(args.max_eur),
            max_new_tokens=int(args.max_new_tokens),
        )
        out = {
            "experiment_id": "EXP-104",
            "mode": mode.value,
            "benchmark_audit": benchmark_audit,
            "dry_run_estimate": est,
        }
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0 if est["within_budget_worst_case"] else 2

    t_start = time.perf_counter()
    if mode is RunMode.SYNTHETIC_SMOKE:
        models = tuple(args.models or DEFAULT_FAKE_MODELS)
        budget = exp100.LiveBudgetTracker(max_budget=float(args.max_eur), currency="EUR", prior_spent=0.0)
        models_results: dict[str, Any] = {}
        for idx, mid in enumerate(models):
            client = FakeExp104Backend(mid, tasks, seed=int(args.seed) + idx * 1000)
            models_results[mid] = evaluate_model_exp104(
                client,
                tasks,
                max_new_tokens=int(args.max_new_tokens),
                sandbox_timeout_s=float(args.sandbox_timeout),
                sandbox_workers=int(args.sandbox_workers),
                bootstrap_iters=int(args.bootstrap_iters),
                seed=int(args.seed) + idx * 1000,
            )
            client.close()
    else:
        models = validate_mistral_only_models(args.models or DEFAULT_MISTRAL_MODELS)
        ckpt = exp100.JsonlCheckpointStore(args.checkpoint_path)
        budget = exp100.LiveBudgetTracker(
            max_budget=float(args.max_eur), currency="EUR", prior_spent=ckpt.prior_spend
        )
        models_results = {}
        for idx, mid in enumerate(models):
            client = MistralExp104Backend(
                mid,
                budget_tracker=budget,
                checkpoint_store=ckpt,
                concurrency=int(args.concurrency),
            )
            try:
                models_results[mid] = evaluate_model_exp104(
                    client,
                    tasks,
                    max_new_tokens=int(args.max_new_tokens),
                    sandbox_timeout_s=float(args.sandbox_timeout),
                    sandbox_workers=int(args.sandbox_workers),
                    bootstrap_iters=int(args.bootstrap_iters),
                    seed=int(args.seed) + idx * 1000,
                )
            finally:
                client.close()

    bud_sum = budget.summary()
    gates = evaluate_exp104_gates(
        models_results,
        benchmark_audit=benchmark_audit,
        budget_summary=bud_sum,
        bootstrap_iters=int(args.bootstrap_iters),
        seed=int(args.seed),
    )

    payload = {
        "experiment_id": "EXP-104",
        "metadata": {
            "mode": mode.value,
            "provider": provider.value if mode is RunMode.REAL else "fake_offline",
            "models": list(models),
            "temperature": 0,
            "thinking_tokens": 0,
            "max_new_tokens": int(args.max_new_tokens),
            "sandbox_timeout_s": float(args.sandbox_timeout),
            "bootstrap_iters": int(args.bootstrap_iters),
            "seed": int(args.seed),
            "zero_anthropic_spend": True,
            "zero_kaggle_spend": True,
            "checkpoint_path": str(args.checkpoint_path),
            "wall_clock_seconds": round(time.perf_counter() - t_start, 3),
        },
        "benchmark_audit": benchmark_audit,
        "budget": bud_sum,
        "models": models_results,
        "gates": gates,
    }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_exp104_markdown(payload), encoding="utf-8")

    print(
        json.dumps(
            {
                "experiment_id": "EXP-104",
                "mode": mode.value,
                "spend_eur": bud_sum["total_cumulative_spend"],
                "H_104_HYGIENE": gates["H_104_HYGIENE"]["passed"],
                "H_104_PREMATURE": gates["H_104_PREMATURE"]["verdict"],
                "H_104_PROPAGATION_BIND": gates["H_104_PROPAGATION_BIND"]["verdict"],
                "H_104_VERIFY_MITIGATION": gates["H_104_VERIFY_MITIGATION"]["verdict"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
