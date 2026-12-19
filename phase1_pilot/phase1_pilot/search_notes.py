"""Benchmarks, prompt formatting, restart-clean scoring, and aggregation for EXP-079.

Implements the two-branch reuse and background-deletion evaluation harness specified in
`01-ssl-as-rl-latent-cot.md` (lines 100-146):

1. Controlled independent two-object state-tracking benchmark with held-out train/eval
   vocabularies and targeted single-object counterfactual backgrounds.
2. Offline local Python background-deletion benchmark using AST symbol-dependence
   extraction and strict file-level train/eval splitting (zero file leakage).
3. Restart-clean reader scoring (`use_cache=False`, zero KV leakage) with single-vs-batch
   parity `< 1e-4` (`DE-003`) and exact first-token + multi-token log-probabilities.
4. Full 6-arm evaluation (`local_only`, `full_context`, `literal_excerpt`, `note_matched`,
   `note_swapped`, `full_plus_note`) and downstream summary statistics (mean log-gains,
   simultaneous both-branch improvement rate, rescues-minus-damage net outcome, and
   targeted counterfactual swap specificity).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import inspect
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Public typed data structures (shared contract with `exp079_search_exit_notes.py`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchTarget:
    """One continuation branch evaluated from the same note/background."""

    branch_id: str
    local_prefix: str
    target: str


@dataclass(frozen=True)
class NoteExample:
    """One background-deletion / multi-branch reuse benchmark example."""

    example_id: str
    domain: str
    background: str
    counterfactual_background: str
    branches: tuple[BranchTarget, ...]
    metadata: dict[str, str]


@dataclass(frozen=True)
class ContinuationScore:
    """Exact teacher-forced continuation log-probability summary."""

    total_logprob: float
    mean_logprob: float
    n_tokens: int
    first_token_logprob: float


@dataclass(frozen=True)
class NoteArmScores:
    """Scores across all six required evaluation arms for a single branch."""

    local_only: ContinuationScore
    full_context: ContinuationScore
    literal_excerpt: ContinuationScore
    note_matched: ContinuationScore
    note_swapped: ContinuationScore
    full_plus_note: ContinuationScore


ARM_NAMES: tuple[str, ...] = (
    "local_only",
    "full_context",
    "literal_excerpt",
    "note_matched",
    "note_swapped",
    "full_plus_note",
)


# ---------------------------------------------------------------------------
# 1. Independent two-object state-tracking benchmark
# ---------------------------------------------------------------------------

_TRAIN_ACTORS: tuple[str, ...] = (
    "Nia",
    "Omar",
    "Lin",
    "Sam",
    "Tara",
    "Devon",
    "Mina",
    "Kofi",
)
_EVAL_ACTORS: tuple[str, ...] = (
    "Asha",
    "Bram",
    "Cora",
    "Dario",
    "Esme",
    "Farid",
)

_TRAIN_OBJECTS: tuple[str, ...] = (
    "key",
    "coin",
    "ring",
    "badge",
    "stamp",
    "watch",
    "medal",
    "ticket",
)
_EVAL_OBJECTS: tuple[str, ...] = (
    "gem",
    "token",
    "brooch",
    "charm",
    "locket",
    "seal",
)

_TRAIN_COLORS: tuple[str, ...] = (
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
)
_EVAL_COLORS: tuple[str, ...] = (
    "silver",
    "brown",
    "orange",
    "purple",
    "gray",
    "pink",
)

_TRAIN_CONTAINERS: tuple[str, ...] = ("box", "drawer", "bag")
_EVAL_CONTAINERS: tuple[str, ...] = ("tin", "crate", "pouch")

_TRAIN_QUERY_TEMPLATES: tuple[str, ...] = (
    "To get the {obj}, {actor} opens the",
    "Looking for the {obj}, {actor} checks the",
    "When {actor} needs the {obj}, {actor} reaches into the",
)
_EVAL_QUERY_TEMPLATES: tuple[str, ...] = (
    "To retrieve the {obj}, {actor} looks inside the",
    "Needing the {obj}, {actor} goes straight to the",
    "To find the {obj}, {actor} opens up the",
)

# Strictly train/eval-disjoint benign narrative distractors (zero overlap with any
# object, color, container-noun, or move/swap action vocabularies).
_TRAIN_DISTRACTORS: tuple[str, ...] = (
    "{actor} pauses to glance at the wall clock above the workbench.",
    "Outside the hallway window, a distant train hums past the station.",
    "{actor} straightens a stack of plain paper notebooks on the desk.",
    "A brief draft rattles the wooden blinds along the east wall.",
    "{actor} checks a short handwritten checklist tucked beside the lamp.",
    "Down the corridor, someone closes a heavy timber door quietly.",
    "{actor} wipes a thin layer of dust off the brass desk handle.",
    "Soft afternoon light shifts across the tiled floor near the doorway.",
)
_EVAL_DISTRACTORS: tuple[str, ...] = (
    "{actor} briefly inspects a folded paper map resting on the shelf.",
    "Beyond the courtyard archway, steady rain taps against the pavement.",
    "{actor} adjusts the reading glasses perched near the ledger.",
    "A quiet kettle begins to simmer in the adjoining kitchen alcove.",
    "{actor} taps a wooden pencil twice against the edge of the table.",
    "From the upstairs landing, footsteps fade toward the stairwell.",
    "{actor} sets a ceramic mug beside a coaster on the windowsill.",
    "Cool evening air drifts through a narrow gap beneath the shutter.",
)

_MID_EVENT_LEADS: tuple[str, ...] = (
    "Then,",
    "After that,",
    "Later,",
    "Subsequently,",
    "Soon after,",
)


@dataclass(frozen=True)
class StateTrackingConfig:
    """Typed generator options for `generate_state_tracking_dataset`.

    Defaults `(1..3 events, 2 objects, 3 containers, 0 distractors)` reproduce the
    original EXP-079 dataset byte-identically.
    """

    min_events: int = 1
    max_events: int = 3
    n_objects: int = 2
    n_containers: int = 3
    n_distractors: int = 0

    def __post_init__(self) -> None:
        if self.min_events < 1:
            raise ValueError(f"min_events must be >= 1, got {self.min_events}")
        if self.max_events < self.min_events:
            raise ValueError(
                f"max_events ({self.max_events}) must be >= min_events ({self.min_events})"
            )
        if self.n_objects < 2:
            raise ValueError(f"n_objects must be >= 2, got {self.n_objects}")
        if self.n_containers < 3:
            raise ValueError(
                f"n_containers must be >= 3 (needed for distinct counterfactual moves), got {self.n_containers}"
            )
        if self.n_distractors < 0:
            raise ValueError(f"n_distractors must be >= 0, got {self.n_distractors}")

    @property
    def is_default(self) -> bool:
        return (
            self.min_events == 1
            and self.max_events == 3
            and self.n_objects == 2
            and self.n_containers == 3
            and self.n_distractors == 0
        )


@dataclass(frozen=True)
class _MoveEvent:
    obj_idx: int  # 0 .. n_objects - 1
    dest: str
    style: int  # 0 or 1 for phrasing variety


@dataclass(frozen=True)
class _SwapContainersEvent:
    first_color: str
    second_color: str
    style: int  # 0 or 1 for phrasing variety


_StateEvent = _MoveEvent | _SwapContainersEvent


def _simulate_state_all(
    inits: Sequence[str],
    events: Sequence[_StateEvent],
) -> tuple[str, ...]:
    """Deterministic state transition for N independent objects.

    Both `_MoveEvent` and `_SwapContainersEvent` act independently on every object:
    changing `inits[0]` or a `_MoveEvent(obj_idx=0, ...)` destination can never alter
    any other object's final location, and because container swaps are bijections on
    container colors, altering object 0's last assignment strictly changes `loc[0]`.
    """
    loc = list(inits)
    for ev in events:
        if isinstance(ev, _MoveEvent):
            loc[ev.obj_idx] = ev.dest
        else:
            ca, cb = ev.first_color, ev.second_color
            for idx in range(len(loc)):
                if loc[idx] == ca:
                    loc[idx] = cb
                elif loc[idx] == cb:
                    loc[idx] = ca
    return tuple(loc)


def _simulate_state(
    init_0: str,
    init_1: str,
    events: Sequence[_StateEvent],
) -> tuple[str, str]:
    """Deterministic state transition for two independent objects."""
    loc_0, loc_1 = _simulate_state_all((init_0, init_1), events)
    return loc_0, loc_1


def _event_lead(step_idx: int, total_events: int) -> str:
    if total_events <= 3:
        return "Next," if step_idx == 0 else ("Then," if step_idx == 1 else "Finally,")
    if step_idx == 0:
        return "Next,"
    if step_idx == total_events - 1:
        return "Finally,"
    return _MID_EVENT_LEADS[(step_idx - 1) % len(_MID_EVENT_LEADS)]


def _render_state_story(
    actor: str,
    objs: Sequence[str],
    noun: str,
    inits: Sequence[str],
    init_order: Sequence[int],
    events: Sequence[_StateEvent],
    distractor_slots: Sequence[tuple[int, str]] = (),
) -> str:
    """Render a natural, unambiguous state-tracking background paragraph."""
    clauses = [
        f"the {objs[idx]} in the {inits[idx]} {noun}" for idx in init_order
    ]
    if len(clauses) == 2:
        s0 = f"{actor} puts {clauses[0]} and {clauses[1]}."
    else:
        s0 = f"{actor} puts {', '.join(clauses[:-1])}, and {clauses[-1]}."

    distractors_by_slot: dict[int, list[str]] = {}
    for slot_idx, text in distractor_slots:
        distractors_by_slot.setdefault(slot_idx, []).append(text)

    sentences = [s0]
    total_events = len(events)
    for step_idx, ev in enumerate(events):
        if step_idx in distractors_by_slot:
            sentences.extend(distractors_by_slot[step_idx])
        lead = _event_lead(step_idx, total_events)
        if isinstance(ev, _MoveEvent):
            obj = objs[ev.obj_idx]
            if ev.style == 0:
                sentences.append(
                    f"{lead} {actor} moves the {obj} to the {ev.dest} {noun}."
                )
            else:
                sentences.append(
                    f"{lead} {actor} places the {obj} into the {ev.dest} {noun}."
                )
        else:
            ca, cb = ev.first_color, ev.second_color
            if ev.style == 0:
                sentences.append(
                    f"{lead} {actor} swaps all contents between the {ca} {noun} "
                    f"and the {cb} {noun}."
                )
            else:
                sentences.append(
                    f"{lead} {actor} exchanges everything in the {ca} {noun} "
                    f"with everything in the {cb} {noun}."
                )
    if total_events in distractors_by_slot:
        sentences.extend(distractors_by_slot[total_events])
    return " ".join(sentences)


def _build_state_split(
    *,
    n_examples: int,
    split_name: str,
    actors: Sequence[str],
    objects: Sequence[str],
    colors: Sequence[str],
    nouns: Sequence[str],
    query_templates: Sequence[str],
    distractors: Sequence[str],
    cfg: StateTrackingConfig,
    rng: random.Random,
) -> list[NoteExample]:
    if n_examples < 0:
        raise ValueError(f"n_examples must be >= 0, got {n_examples}")
    if cfg.n_objects > len(objects):
        raise ValueError(
            f"n_objects ({cfg.n_objects}) exceeds {split_name} vocabulary size ({len(objects)})"
        )
    if cfg.n_containers > len(colors):
        raise ValueError(
            f"n_containers ({cfg.n_containers}) exceeds {split_name} color vocabulary size ({len(colors)})"
        )

    examples: list[NoteExample] = []
    seen_backgrounds: set[str] = set()
    max_attempts = max(64, n_examples * 25)
    attempts = 0
    event_counts = tuple(range(cfg.min_events, cfg.max_events + 1))

    while len(examples) < n_examples and attempts < max_attempts:
        attempts += 1
        actor = rng.choice(actors)
        chosen_objs = tuple(rng.sample(list(objects), cfg.n_objects))
        obj_0, obj_1 = chosen_objs[0], chosen_objs[1]
        palette = tuple(rng.sample(list(colors), cfg.n_containers))
        noun = rng.choice(nouns)

        # Independent uniform initial placement (objects may share containers).
        inits = tuple(rng.choice(palette) for _ in range(cfg.n_objects))
        init_0, init_1 = inits[0], inits[1]
        if cfg.n_objects == 2:
            init_order_swapped = bool(rng.getrandbits(1))
            init_order: tuple[int, ...] = (1, 0) if init_order_swapped else (0, 1)
        else:
            init_order = tuple(rng.sample(range(cfg.n_objects), cfg.n_objects))

        # Event count in [min_events, max_events], always including >= 1 container swap.
        # Choosing swap pairs uniformly from all unordered pairs preserves exact
        # statistical independence of (final_0, final_1) while defeating surface
        # heuristics (first-container, last-container, and last-container-with-object).
        n_events = rng.choice(event_counts)
        swap_pairs = tuple(
            (palette[i], palette[j])
            for i in range(len(palette))
            for j in range(i + 1, len(palette))
        )

        events: list[_StateEvent] = []
        loc = list(inits)

        def _make_swap() -> _SwapContainersEvent:
            ca, cb = rng.choice(swap_pairs)
            if rng.getrandbits(1):
                ca, cb = cb, ca
            return _SwapContainersEvent(
                first_color=ca, second_color=cb, style=int(rng.getrandbits(1))
            )

        def _make_move(obj_idx: int) -> _MoveEvent:
            choices = [c for c in palette if c != loc[obj_idx]]
            dest = rng.choice(choices)
            return _MoveEvent(obj_idx=obj_idx, dest=dest, style=int(rng.getrandbits(1)))

        if n_events == 1:
            ev = _make_swap()
            events.append(ev)
        else:
            # Build (n_events - 1) mixed move/swap events followed by a final swap
            # (with 80% probability) or interleaved swap (20%) so every story contains
            # >= 1 swap and most end with a container swap that breaks object-mention copy.
            has_swap = False
            for step in range(n_events):
                is_last = step == n_events - 1
                if is_last and (not has_swap or rng.random() < 0.80):
                    ev: _StateEvent = _make_swap()
                elif rng.random() < 0.45:
                    ev = _make_swap()
                else:
                    obj_idx = (
                        int(rng.getrandbits(1))
                        if cfg.n_objects == 2
                        else rng.randrange(cfg.n_objects)
                    )
                    ev = _make_move(obj_idx)
                if isinstance(ev, _SwapContainersEvent):
                    has_swap = True
                events.append(ev)
                loc = list(_simulate_state_all(loc, (ev,)))

        finals = _simulate_state_all(inits, events)
        final_0, final_1 = finals[0], finals[1]

        # Construct counterfactual background altering ONLY obj_0's final state.
        cf_inits = list(inits)
        cf_events = list(events)
        last_move_0_idx: int | None = None
        for idx, ev in enumerate(events):
            if isinstance(ev, _MoveEvent) and ev.obj_idx == 0:
                last_move_0_idx = idx

        if last_move_0_idx is not None:
            pre_loc_0 = _simulate_state_all(inits, events[:last_move_0_idx])[0]
            orig_ev = events[last_move_0_idx]
            assert isinstance(orig_ev, _MoveEvent)
            alt_dests = [
                c for c in palette if c != orig_ev.dest and c != pre_loc_0
            ]
            cf_dest = rng.choice(alt_dests)
            cf_events[last_move_0_idx] = _MoveEvent(
                obj_idx=0, dest=cf_dest, style=orig_ev.style
            )
        else:
            alt_inits = [c for c in palette if c != init_0]
            cf_inits[0] = rng.choice(alt_inits)

        cf_finals = _simulate_state_all(cf_inits, cf_events)
        cf_final_0, cf_final_1 = cf_finals[0], cf_finals[1]
        assert cf_final_0 != final_0, "counterfactual must alter branch_0 target"
        assert cf_final_1 == final_1, "counterfactual must preserve branch_1 target"
        assert cf_finals[1:] == finals[1:], "counterfactual must preserve all non-obj_0 states"

        # Optional benign narrative distractors interleaved between events (identical in
        # background and counterfactual_background). Zero RNG calls when n_distractors == 0.
        distractor_slots: list[tuple[int, str]] = []
        if cfg.n_distractors > 0:
            if cfg.n_distractors <= len(distractors):
                chosen_distractors = rng.sample(list(distractors), cfg.n_distractors)
            else:
                chosen_distractors = rng.choices(list(distractors), k=cfg.n_distractors)
            # Interleave across gaps before each event (keeping initial sentence first
            # and "Finally, ..." last).
            for d_tmpl in chosen_distractors:
                slot = rng.randrange(len(events))
                distractor_slots.append((slot, d_tmpl.format(actor=actor)))

        background = _render_state_story(
            actor=actor,
            objs=chosen_objs,
            noun=noun,
            inits=inits,
            init_order=init_order,
            events=events,
            distractor_slots=distractor_slots,
        )
        if background in seen_backgrounds:
            continue
        seen_backgrounds.add(background)

        counterfactual_background = _render_state_story(
            actor=actor,
            objs=chosen_objs,
            noun=noun,
            inits=cf_inits,
            init_order=init_order,
            events=cf_events,
            distractor_slots=distractor_slots,
        )

        tmpl_0 = rng.choice(query_templates)
        tmpl_1 = rng.choice(query_templates)
        branch_0 = BranchTarget(
            branch_id="branch_0",
            local_prefix=tmpl_0.format(obj=obj_0, actor=actor),
            target=f" {final_0}",
        )
        branch_1 = BranchTarget(
            branch_id="branch_1",
            local_prefix=tmpl_1.format(obj=obj_1, actor=actor),
            target=f" {final_1}",
        )

        metadata: dict[str, str] = {
            "split": split_name,
            "actor": actor,
            "obj_0": obj_0,
            "obj_1": obj_1,
            "containers": ",".join(palette),
            "noun": noun,
            "init_0": init_0,
            "init_1": init_1,
            "target_0": final_0,
            "target_1": final_1,
            "cf_target_0": cf_final_0,
            "cf_target_1": cf_final_1,
            "n_events": str(n_events),
            "edited_branch": "branch_0",
            "unedited_branch": "branch_1",
        }
        if not cfg.is_default:
            metadata["n_objects"] = str(cfg.n_objects)
            metadata["n_containers"] = str(cfg.n_containers)
            metadata["n_distractors"] = str(cfg.n_distractors)
            if cfg.n_objects > 2:
                metadata["extra_objects"] = ",".join(chosen_objs[2:])

        ex_idx = len(examples)
        examples.append(
            NoteExample(
                example_id=f"state_{split_name}_{ex_idx:04d}",
                domain="state_tracking",
                background=background,
                counterfactual_background=counterfactual_background,
                branches=(branch_0, branch_1),
                metadata=metadata,
            )
        )

    return examples


def generate_state_tracking_dataset(
    n_train: int,
    n_eval: int,
    seed: int = 0,
    *,
    min_events: int = 1,
    max_events: int = 3,
    n_objects: int = 2,
    n_containers: int = 3,
    n_distractors: int = 0,
    config: StateTrackingConfig | None = None,
) -> tuple[list[NoteExample], list[NoteExample]]:
    """Generate deterministic train/eval splits for independent state tracking.

    Properties:
    - Train and eval use strictly disjoint actor, object, color, container-noun,
      query-template, and distractor vocabularies (100% held-out combinations).
    - Two independent branches per example (`branch_0` queries object 0, `branch_1`
      queries object 1) with independent uniform target distributions.
    - Configurable event count (`min_events..max_events`), object count (`n_objects`),
      container palette size (`n_containers`), and interleaved benign distractors
      (`n_distractors`). Defaults `(1..3, 2, 3, 0)` reproduce EXP-079 byte-identically.
    - `counterfactual_background` alters ONLY object 0's final container while
      leaving object 1 (and any extra objects) strictly unchanged.
    """
    cfg = config or StateTrackingConfig(
        min_events=min_events,
        max_events=max_events,
        n_objects=n_objects,
        n_containers=n_containers,
        n_distractors=n_distractors,
    )
    train_rng = random.Random(seed * 10007 + 17)
    eval_rng = random.Random(seed * 10007 + 97)
    train = _build_state_split(
        n_examples=n_train,
        split_name="train",
        actors=_TRAIN_ACTORS,
        objects=_TRAIN_OBJECTS,
        colors=_TRAIN_COLORS,
        nouns=_TRAIN_CONTAINERS,
        query_templates=_TRAIN_QUERY_TEMPLATES,
        distractors=_TRAIN_DISTRACTORS,
        cfg=cfg,
        rng=train_rng,
    )
    eval_split = _build_state_split(
        n_examples=n_eval,
        split_name="eval",
        actors=_EVAL_ACTORS,
        objects=_EVAL_OBJECTS,
        colors=_EVAL_COLORS,
        nouns=_EVAL_CONTAINERS,
        query_templates=_EVAL_QUERY_TEMPLATES,
        distractors=_EVAL_DISTRACTORS,
        cfg=cfg,
        rng=eval_rng,
    )
    return train, eval_split


# ---------------------------------------------------------------------------
# 2. Local offline Python background-deletion benchmark
# ---------------------------------------------------------------------------

_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".venv",
        ".git",
        "site-packages",
        "dist-packages",
        "test",
        "tests",
        "idlelib",
        "tkinter",
        "turtledemo",
        "lib2to3",
        "ensurepip",
        "venv",
        "distutils",
        "runs",
        "encodings",
        "pydoc_data",
        "lib-dynload",
        "__phello__",
    }
)

_IGNORED_SYMBOL_NAMES: frozenset[str] = frozenset(
    {
        "self",
        "cls",
        "None",
        "True",
        "False",
        "Any",
        "annotations",
        "__future__",
        "__all__",
        "__name__",
        "__file__",
        "__doc__",
    }
)


def _defined_symbols_in_stmt(node: ast.stmt) -> set[str]:
    """Extract module-level symbols introduced by an AST statement."""
    names: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            sym = alias.asname or alias.name.split(".")[0]
            names.add(sym)
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name == "*":
                continue
            sym = alias.asname or alias.name
            names.add(sym)
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.add(node.name)
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    names.add(sub.id)
    elif isinstance(node, ast.AnnAssign):
        if isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return {n for n in names if len(n) >= 2 and n not in _IGNORED_SYMBOL_NAMES}


def _line_to_loaded_names(node: ast.AST) -> dict[int, set[str]]:
    """Precompute loaded `ast.Name` identifiers indexed by source line in one pass."""
    by_line: dict[int, set[str]] = {}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            lineno = getattr(sub, "lineno", None)
            if lineno is not None:
                by_line.setdefault(lineno, set()).add(sub.id)
    return by_line


def _iter_candidate_functions(stmts: Sequence[ast.stmt]) -> list[ast.AST]:
    """Collect top-level functions and class methods from statements after background."""
    out: list[ast.AST] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(stmt)
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(item)
    return out


def _extract_branch_from_func(
    fn_node: ast.AST,
    lines: list[str],
    bg_symbols: set[str],
    line_names: dict[int, set[str]] | None = None,
) -> tuple[str, str, set[str], tuple[int, int]] | None:
    """Split a function into `(local_prefix, target)` where `target` uses `bg_symbols`."""
    start = getattr(fn_node, "lineno", None)
    end = getattr(fn_node, "end_lineno", None)
    if start is None or end is None:
        return None
    n_lines = end - start + 1
    if n_lines < 4 or n_lines > 45:
        return None

    fn_lines = lines[start - 1 : end]
    non_empty_offsets = [i for i, ln in enumerate(fn_lines) if ln.strip()]
    if len(non_empty_offsets) < 4:
        return None

    by_line = _line_to_loaded_names(fn_node) if line_names is None else line_names
    # Quick check: skip functions that never reference any background symbol.
    fn_bg_lines = {
        ln: (names & bg_symbols)
        for ln, names in by_line.items()
        if start <= ln <= end and (names & bg_symbols)
    }
    if not fn_bg_lines:
        return None

    # Candidate split offsets (prefer splitting roughly midway through the function).
    mid = max(2, len(fn_lines) // 2)
    candidate_cuts = sorted(
        range(2, len(fn_lines) - 1),
        key=lambda c: abs(c - mid),
    )

    best_with_new_sym: tuple[str, str, set[str], tuple[int, int]] | None = None
    best_any_sym: tuple[str, str, set[str], tuple[int, int]] | None = None

    for cut in candidate_cuts:
        prefix_lines = fn_lines[:cut]
        # Take 2 to 5 lines as continuation target (capped cleanly in chars).
        for span_len in (3, 4, 2, 5):
            tgt_end = min(len(fn_lines), cut + span_len)
            target_lines = fn_lines[cut:tgt_end]
            target_text = "".join(target_lines)
            if not target_text.strip():
                continue
            if not (20 <= len(target_text) <= 280):
                continue

            prefix_text = "".join(prefix_lines)
            if not prefix_text.endswith("\n"):
                prefix_text += "\n"
            if len(prefix_text.strip()) < 16:
                continue

            tgt_start_lineno = start + cut
            tgt_end_lineno = start + tgt_end - 1
            used_in_target: set[str] = set()
            for ln in range(tgt_start_lineno, tgt_end_lineno + 1):
                if ln in fn_bg_lines:
                    used_in_target |= fn_bg_lines[ln]
            if not used_in_target:
                continue

            used_in_prefix: set[str] = set()
            for ln in range(start, tgt_start_lineno):
                if ln in fn_bg_lines:
                    used_in_prefix |= fn_bg_lines[ln]
            unseen_in_prefix = used_in_target - used_in_prefix
            result = (prefix_text, target_text, used_in_target, (start, end))
            if unseen_in_prefix:
                best_with_new_sym = result
                break
            if best_any_sym is None:
                best_any_sym = result
        if best_with_new_sym is not None:
            break

    return best_with_new_sym or best_any_sym


def _extract_python_examples_from_file(
    path: Path,
    source: str,
    file_label: str,
    file_hash: str,
    max_per_file: int = 2,
) -> list[dict[str, Any]]:
    """Extract up to `max_per_file` two-branch examples from a single Python file."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    if len(tree.body) < 3:
        return []

    lines = source.splitlines(keepends=True)
    stmts = tree.body
    file_line_names = _line_to_loaded_names(tree)

    # Determine candidate split indices where background is non-trivial and followed
    # by at least two functions/methods referencing symbols defined in the background.
    n_stmts = len(stmts)
    candidate_splits: list[int] = []
    for frac in (0.25, 0.40, 0.55, 0.15):
        idx = max(1, min(n_stmts - 1, int(round(frac * n_stmts))))
        if idx not in candidate_splits:
            candidate_splits.append(idx)
    # Also try right after the contiguous prefix of imports/constants/early defs.
    for idx in range(1, min(n_stmts, 12)):
        if idx not in candidate_splits:
            candidate_splits.append(idx)

    for split_idx in candidate_splits:
        bg_stmts = stmts[:split_idx]
        after_stmts = stmts[split_idx:]
        bg_end_line = getattr(bg_stmts[-1], "end_lineno", None)
        if bg_end_line is None:
            continue

        bg_start_line = getattr(bg_stmts[0], "lineno", 1)
        # Skip massive leading module docstrings when computing background slice.
        if (
            len(bg_stmts) > 1
            and isinstance(bg_stmts[0], ast.Expr)
            and isinstance(bg_stmts[0].value, ast.Constant)
            and isinstance(bg_stmts[0].value.value, str)
        ):
            bg_start_line = getattr(bg_stmts[1], "lineno", bg_start_line)

        bg_text = "".join(lines[bg_start_line - 1 : bg_end_line]).strip()
        if not (80 <= len(bg_text) <= 2200):
            continue

        bg_symbols: set[str] = set()
        for st in bg_stmts:
            bg_symbols |= _defined_symbols_in_stmt(st)
        if len(bg_symbols) < 2:
            continue

        candidates: list[tuple[str, str, set[str], tuple[int, int]]] = []
        for fn in _iter_candidate_functions(after_stmts):
            fn_start = getattr(fn, "lineno", 0)
            if fn_start <= bg_end_line:
                continue
            extracted = _extract_branch_from_func(
                fn, lines, bg_symbols, line_names=file_line_names
            )
            if extracted is not None:
                candidates.append(extracted)

        # Pair strictly non-overlapping functions into two-branch examples.
        disjoint_pairs: list[
            tuple[
                tuple[str, str, set[str], tuple[int, int]],
                tuple[str, str, set[str], tuple[int, int]],
            ]
        ] = []
        used_ranges: list[tuple[int, int]] = []
        selected: list[tuple[str, str, set[str], tuple[int, int]]] = []
        for cand in candidates:
            c_start, c_end = cand[3]
            if all(c_end < u_start or c_start > u_end for u_start, u_end in used_ranges):
                selected.append(cand)
                used_ranges.append((c_start, c_end))

        for i in range(0, len(selected) - 1, 2):
            disjoint_pairs.append((selected[i], selected[i + 1]))
            if len(disjoint_pairs) >= max_per_file:
                break

        if disjoint_pairs:
            out: list[dict[str, Any]] = []
            for pair_idx, (c0, c1) in enumerate(disjoint_pairs):
                out.append(
                    {
                        "source_file": file_label,
                        "file_sha256": file_hash,
                        "pair_idx": pair_idx,
                        "background": bg_text,
                        "branch_0": BranchTarget(
                            branch_id="branch_0",
                            local_prefix=c0[0],
                            target=c0[1],
                        ),
                        "branch_1": BranchTarget(
                            branch_id="branch_1",
                            local_prefix=c1[0],
                            target=c1[1],
                        ),
                        "bg_symbols_b0": sorted(c0[2]),
                        "bg_symbols_b1": sorted(c1[2]),
                    }
                )
            return out

    return []


def _discover_python_files(source_dirs: list[str] | None) -> list[tuple[str, Path]]:
    """Deterministically discover local Python source files (zero network)."""
    discovered: list[tuple[str, Path]] = []
    seen_resolved: set[Path] = set()

    def _add_file(label: str, p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            return
        if resolved in seen_resolved or not resolved.is_file():
            return
        seen_resolved.add(resolved)
        discovered.append((label, resolved))

    def _walk_dir(root: Path, prefix: str, recursive: bool) -> None:
        if not root.is_dir():
            return
        if not recursive:
            for child in sorted(root.iterdir(), key=lambda x: x.name):
                if child.is_file() and child.suffix == ".py" and not child.name.startswith("_"):
                    _add_file(f"{prefix}/{child.name}", child)
            return
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _SKIP_DIR_NAMES and not d.startswith(".")
            )
            rel_dir = Path(dirpath).relative_to(root)
            for fname in sorted(filenames):
                if not fname.endswith(".py") or fname.startswith("."):
                    continue
                full = Path(dirpath) / fname
                rel = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
                _add_file(f"{prefix}/{rel}", full)

    if source_dirs is not None:
        for idx, raw_dir in enumerate(source_dirs):
            p = Path(raw_dir)
            if p.is_file() and p.suffix == ".py":
                _add_file(f"src{idx}/{p.name}", p)
            elif p.is_dir():
                _walk_dir(p, f"src{idx}_{p.name}", recursive=True)
        return discovered

    # Default offline sources: local repo code first (all tracks), then Python stdlib recursively.
    pkg_dir = Path(__file__).resolve().parent
    pilot_dir = pkg_dir.parent
    repo_root = pilot_dir.parent
    _walk_dir(pkg_dir, "repo/phase1_pilot", recursive=True)
    _walk_dir(pilot_dir / "scripts", "repo/scripts", recursive=False)
    for track_dir in ("track2_h2", "track3_h3"):
        tpath = repo_root / track_dir
        if tpath.is_dir():
            _walk_dir(tpath, f"repo/{track_dir}", recursive=True)

    stdlib_dir = Path(os.__file__).resolve().parent
    _walk_dir(stdlib_dir, "stdlib", recursive=True)

    return discovered


def build_python_bg_dataset(
    max_examples: int = 200,
    seed: int = 0,
    source_dirs: list[str] | None = None,
) -> tuple[list[NoteExample], list[NoteExample]]:
    """Build deterministic real-Python background-deletion train/eval splits.

    Properties:
    - Uses strictly local Python files (repo + stdlib by default, or caller-supplied
      `source_dirs`), zero network calls.
    - Parses Python via `ast` to guarantee that BOTH disjoint continuation branches
      (`branch_0`, `branch_1`) explicitly reference symbols defined in `background`.
    - Splits strictly by source file (and content SHA-256) so zero files leak between
      train and eval splits, including `counterfactual_background` pairing within split.
    """
    if max_examples < 0:
        raise ValueError(f"max_examples must be >= 0, got {max_examples}")
    if max_examples == 0:
        return [], []

    files = _discover_python_files(source_dirs)
    seen_hashes: set[str] = set()
    by_file: list[tuple[str, list[dict[str, Any]]]] = []

    # Collect slightly more files than strictly needed before deterministic file shuffle
    # so both train and eval splits get broad file diversity.
    target_file_pool = max(40, max_examples * 2)
    for label, path in files:
        try:
            if path.stat().st_size > 200_000:
                continue
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        file_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if file_hash in seen_hashes:
            continue
        seen_hashes.add(file_hash)

        raw_items = _extract_python_examples_from_file(
            path=path,
            source=source,
            file_label=label,
            file_hash=file_hash,
            max_per_file=3,
        )
        if raw_items:
            by_file.append((label, raw_items))
            if len(by_file) >= target_file_pool:
                break

    if not by_file:
        return [], []

    rng = random.Random(seed)
    rng.shuffle(by_file)

    if len(by_file) == 1:
        train_files = by_file
        eval_files: list[tuple[str, list[dict[str, Any]]]] = []
    else:
        n_eval_files = max(1, int(round(0.25 * len(by_file))))
        n_eval_files = min(n_eval_files, len(by_file) - 1)
        eval_files = by_file[:n_eval_files]
        train_files = by_file[n_eval_files:]

    n_eval_cap = max(1, int(round(0.25 * max_examples))) if max_examples >= 2 else 0
    n_train_cap = max_examples - n_eval_cap

    def _flatten_capped(
        file_groups: list[tuple[str, list[dict[str, Any]]]], cap: int
    ) -> list[dict[str, Any]]:
        if cap <= 0 or not file_groups:
            return []
        # Round-robin across files first to maximize unique-file coverage.
        out: list[dict[str, Any]] = []
        round_idx = 0
        while len(out) < cap:
            added = False
            for _, items in file_groups:
                if round_idx < len(items):
                    out.append(items[round_idx])
                    added = True
                    if len(out) >= cap:
                        break
            if not added:
                break
            round_idx += 1
        return out

    train_raw = _flatten_capped(train_files, n_train_cap)
    eval_raw = _flatten_capped(eval_files, n_eval_cap)

    def _materialize(
        items: list[dict[str, Any]],
        split_name: str,
    ) -> list[NoteExample]:
        examples: list[NoteExample] = []
        n = len(items)
        for idx, item in enumerate(items):
            cf_item: dict[str, Any] | None = None
            # Strictly pair counterfactual background from a different file in the SAME split
            # (never cross-split, preventing any train->eval file leakage).
            for offset in range(1, n):
                cand = items[(idx + offset) % n]
                if (
                    cand["source_file"] != item["source_file"]
                    and cand["background"] != item["background"]
                ):
                    cf_item = cand
                    break
            if cf_item is None:
                cf_bg = "# Empty alternative module background\n"
                cf_file = "synthetic_fallback"
            else:
                cf_bg = str(cf_item["background"])
                cf_file = str(cf_item["source_file"])

            examples.append(
                NoteExample(
                    example_id=f"pybg_{split_name}_{idx:04d}",
                    domain="python_bg",
                    background=str(item["background"]),
                    counterfactual_background=cf_bg,
                    branches=(item["branch_0"], item["branch_1"]),
                    metadata={
                        "split": split_name,
                        "source_file": str(item["source_file"]),
                        "file_sha256": str(item["file_sha256"])[:16],
                        "cf_source_file": cf_file,
                        "bg_symbols_b0": ",".join(item["bg_symbols_b0"]),
                        "bg_symbols_b1": ",".join(item["bg_symbols_b1"]),
                        "edited_branch": "branch_0",
                        "unedited_branch": "branch_1",
                    },
                )
            )
        return examples

    train_examples = _materialize(train_raw, "train")
    eval_examples = _materialize(eval_raw, "eval")
    return train_examples, eval_examples


# ---------------------------------------------------------------------------
# 3. Literal excerpt & exact reader prompt formatting
# ---------------------------------------------------------------------------


def make_literal_excerpt(background: str, max_chars: int) -> str:
    """Return an equal-budget literal excerpt of `background` truncated cleanly."""
    if max_chars <= 0:
        return ""
    text = background.strip()
    if len(text) <= max_chars:
        return text

    # Prefer cutting cleanly at the last whitespace boundary within budget,
    # falling back to an exact character slice if no reasonable boundary exists.
    window = text[:max_chars]
    min_keep = max(1, max_chars // 2)
    for sep in ("\n", " "):
        pos = window.rfind(sep)
        if pos >= min_keep:
            return window[:pos].rstrip()
    return window.rstrip()


def format_reader_prompt(
    note: str | None, background: str | None, local_prefix: str
) -> str:
    """Build exact, consistent reader input across all 6 evaluation arms.

    - `local_only`: `note=None, background=None` -> `local_prefix`
    - `full_context`: `note=None, background=B` -> `Background:\\n{B}\\n\\n{local_prefix}`
    - `note_matched` / `note_swapped` / `literal_excerpt`:
      `note=Z, background=None` -> `Note:\\n{Z}\\n\\n{local_prefix}`
    - `full_plus_note`: `note=Z, background=B` ->
      `Note:\\n{Z}\\n\\nBackground:\\n{B}\\n\\n{local_prefix}`

    Every arm ends with the identical `local_prefix` boundary immediately before `target`.
    """
    sections: list[str] = []
    if note is not None:
        sections.append(f"Note:\n{note.strip()}")
    if background is not None:
        sections.append(f"Background:\n{background.strip()}")
    if not sections:
        return local_prefix
    return "\n\n".join(sections) + "\n\n" + local_prefix


# ---------------------------------------------------------------------------
# 4. Restart-clean reader scoring (single + batched with <1e-4 parity)
# ---------------------------------------------------------------------------


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(x) for x in ids]


def _resolve_pad_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        return int(eos_id)
    return 0


def _resolve_max_positions(model: Any) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    for attr in ("n_positions", "max_position_embeddings", "max_seq_len"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _call_causal_lm(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Invoke a causal LM strictly with `use_cache=False` (zero KV-cache reuse)."""
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if has_varkw or "attention_mask" in params:
            kwargs["attention_mask"] = attention_mask
        if has_varkw or "use_cache" in params:
            kwargs["use_cache"] = False
    except (TypeError, ValueError):
        kwargs["attention_mask"] = attention_mask
        kwargs["use_cache"] = False

    out = model(**kwargs)
    logits = out.logits if hasattr(out, "logits") else out[0]
    return logits


def _prepare_pair_ids(
    tokenizer: Any,
    prefix: str,
    target: str,
    max_pos: int | None,
) -> tuple[list[int], list[int]]:
    prefix_ids = _encode_no_special(tokenizer, prefix)
    target_ids = _encode_no_special(tokenizer, target)
    if not target_ids:
        raise ValueError(f"target must tokenize to at least 1 token, got {target!r}")
    if not prefix_ids:
        bos = getattr(tokenizer, "bos_token_id", None)
        eos = getattr(tokenizer, "eos_token_id", None)
        fallback = bos if bos is not None else eos
        if fallback is None:
            raise ValueError("prefix tokenized to 0 tokens and tokenizer has no BOS/EOS")
        prefix_ids = [int(fallback)]

    if max_pos is not None:
        max_prefix = max_pos - (len(target_ids) - 1)
        if max_prefix < 1:
            raise ValueError(
                f"target ({len(target_ids)} tokens) exceeds model max_pos ({max_pos})"
            )
        if len(prefix_ids) > max_prefix:
            # Keep the rightmost prefix tokens so the local continuation boundary stays intact.
            prefix_ids = prefix_ids[-max_prefix:]

    return prefix_ids, target_ids


@torch.no_grad()
def score_continuation_nll(
    model: Any,
    tokenizer: Any,
    prefix: str,
    target: str,
    device: str = "cpu",
) -> ContinuationScore:
    """Score `log P(target | prefix)` from a strictly restarted reader (zero KV cache).

    Constructs fresh `input_ids = prefix_ids + target_ids[:-1]` with `use_cache=False`
    and `past_key_values=None`, returning exact `total_logprob`, `mean_logprob`,
    `n_tokens`, and `first_token_logprob`.
    """
    dev = torch.device(device)
    max_pos = _resolve_max_positions(model)
    prefix_ids, target_ids = _prepare_pair_ids(tokenizer, prefix, target, max_pos)

    seq_ids = prefix_ids + target_ids[:-1]
    inp = torch.tensor([seq_ids], dtype=torch.long, device=dev)
    mask = torch.ones_like(inp, dtype=torch.long, device=dev)
    tgt = torch.tensor(target_ids, dtype=torch.long, device=dev)

    was_training = bool(getattr(model, "training", False))
    if was_training and hasattr(model, "eval"):
        model.eval()
    try:
        logits = _call_causal_lm(model, inp, mask)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    len_p = len(prefix_ids)
    len_t = len(target_ids)
    pred_logits = logits[0, len_p - 1 : len_p - 1 + len_t, :].float()
    log_probs = F.log_softmax(pred_logits, dim=-1)
    tok_lps = log_probs[torch.arange(len_t, device=log_probs.device), tgt]

    total_lp = float(tok_lps.sum().item())
    return ContinuationScore(
        total_logprob=total_lp,
        mean_logprob=float(total_lp / len_t),
        n_tokens=len_t,
        first_token_logprob=float(tok_lps[0].item()),
    )


@torch.no_grad()
def score_continuations_batch(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    device: str = "cpu",
    batch_size: int = 16,
) -> list[ContinuationScore]:
    """Batched right-padded scoring guaranteed to match `score_continuation_nll` (<1e-4).

    Right-padding keeps every real token at its exact unpadded position `0..L_i-1`
    with zero pad tokens to the left, so causal self-attention produces identical
    per-token logits to single-sequence evaluation across GPT-2, Llama, and Qwen2.
    """
    if not pairs:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = torch.device(device)
    pad_id = _resolve_pad_id(tokenizer)
    max_pos = _resolve_max_positions(model)

    prepared = [_prepare_pair_ids(tokenizer, p, t, max_pos) for p, t in pairs]
    results: list[ContinuationScore] = []

    was_training = bool(getattr(model, "training", False))
    if was_training and hasattr(model, "eval"):
        model.eval()
    try:
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            seqs = [p_ids + t_ids[:-1] for p_ids, t_ids in chunk]
            max_len = max(len(s) for s in seqs)
            bsz = len(chunk)

            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=dev)
            mask = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
            for row, seq in enumerate(seqs):
                n = len(seq)
                inp[row, :n] = torch.tensor(seq, dtype=torch.long, device=dev)
                mask[row, :n] = 1

            logits = _call_causal_lm(model, inp, mask)

            for row, (p_ids, t_ids) in enumerate(chunk):
                len_p = len(p_ids)
                len_t = len(t_ids)
                pred_logits = logits[row, len_p - 1 : len_p - 1 + len_t, :].float()
                log_probs = F.log_softmax(pred_logits, dim=-1)
                tgt = torch.tensor(t_ids, dtype=torch.long, device=log_probs.device)
                tok_lps = log_probs[torch.arange(len_t, device=log_probs.device), tgt]
                total_lp = float(tok_lps.sum().item())
                results.append(
                    ContinuationScore(
                        total_logprob=total_lp,
                        mean_logprob=float(total_lp / len_t),
                        n_tokens=len_t,
                        first_token_logprob=float(tok_lps[0].item()),
                    )
                )
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    return results


def evaluate_note_arms(
    model: Any,
    tokenizer: Any,
    ex: NoteExample,
    note: str,
    swapped_note: str,
    device: str = "cpu",
) -> dict[str, NoteArmScores]:
    """Evaluate all 6 reader arms on every branch of `ex` using a restarted reader."""
    excerpt = make_literal_excerpt(ex.background, max_chars=len(note.strip()))
    pairs: list[tuple[str, str]] = []
    for branch in ex.branches:
        pairs.append((format_reader_prompt(None, None, branch.local_prefix), branch.target))
        pairs.append(
            (format_reader_prompt(None, ex.background, branch.local_prefix), branch.target)
        )
        pairs.append(
            (format_reader_prompt(excerpt, None, branch.local_prefix), branch.target)
        )
        pairs.append((format_reader_prompt(note, None, branch.local_prefix), branch.target))
        pairs.append(
            (format_reader_prompt(swapped_note, None, branch.local_prefix), branch.target)
        )
        pairs.append(
            (format_reader_prompt(note, ex.background, branch.local_prefix), branch.target)
        )

    scores = score_continuations_batch(
        model=model,
        tokenizer=tokenizer,
        pairs=pairs,
        device=device,
        batch_size=12,
    )

    out: dict[str, NoteArmScores] = {}
    for idx, branch in enumerate(ex.branches):
        base = idx * 6
        out[branch.branch_id] = NoteArmScores(
            local_only=scores[base + 0],
            full_context=scores[base + 1],
            literal_excerpt=scores[base + 2],
            note_matched=scores[base + 3],
            note_swapped=scores[base + 4],
            full_plus_note=scores[base + 5],
        )
    return out


# ---------------------------------------------------------------------------
# 5. Summary & downstream outcome aggregation
# ---------------------------------------------------------------------------


def _coerce_continuation_score(obj: Any) -> ContinuationScore:
    if isinstance(obj, ContinuationScore):
        return obj
    if isinstance(obj, Mapping):
        return ContinuationScore(
            total_logprob=float(obj["total_logprob"]),
            mean_logprob=float(obj["mean_logprob"]),
            n_tokens=int(obj["n_tokens"]),
            first_token_logprob=float(obj["first_token_logprob"]),
        )
    raise TypeError(f"Expected ContinuationScore or mapping, got {type(obj).__name__}")


def _coerce_arm_scores(obj: Any) -> NoteArmScores:
    if isinstance(obj, NoteArmScores):
        return obj
    if isinstance(obj, Mapping):
        return NoteArmScores(
            local_only=_coerce_continuation_score(obj["local_only"]),
            full_context=_coerce_continuation_score(obj["full_context"]),
            literal_excerpt=_coerce_continuation_score(obj["literal_excerpt"]),
            note_matched=_coerce_continuation_score(obj["note_matched"]),
            note_swapped=_coerce_continuation_score(obj["note_swapped"]),
            full_plus_note=_coerce_continuation_score(obj["full_plus_note"]),
        )
    raise TypeError(f"Expected NoteArmScores or mapping, got {type(obj).__name__}")


def _parse_eval_record(
    record: Mapping[str, Any],
) -> tuple[dict[str, NoteArmScores], str, str]:
    """Parse canonical or flat eval record into `(branch_arms, edited_branch, unedited_branch)`."""
    raw_branches: Mapping[str, Any] | None = None
    for key in ("arms", "branches", "branch_scores"):
        val = record.get(key)
        if isinstance(val, Mapping):
            raw_branches = val
            break

    if raw_branches is None:
        # Accept direct `evaluate_note_arms(...)` output mapping branch_id -> NoteArmScores.
        raw_branches = {
            k: v
            for k, v in record.items()
            if isinstance(v, NoteArmScores)
            or (isinstance(v, Mapping) and "local_only" in v and "note_matched" in v)
        }

    branch_arms = {str(k): _coerce_arm_scores(v) for k, v in raw_branches.items()}
    if not branch_arms:
        raise ValueError("Evaluation record contains no branch arm scores")

    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    ordered_ids = list(branch_arms.keys())
    default_edited = "branch_0" if "branch_0" in branch_arms else ordered_ids[0]
    default_unedited = (
        "branch_1"
        if "branch_1" in branch_arms
        else (ordered_ids[1] if len(ordered_ids) > 1 else ordered_ids[0])
    )
    edited_branch = str(
        record.get("edited_branch") or meta.get("edited_branch") or default_edited
    )
    unedited_branch = str(
        record.get("unedited_branch") or meta.get("unedited_branch") or default_unedited
    )
    return branch_arms, edited_branch, unedited_branch


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def summarize_eval_records(records: list[dict], tie_tol: float = 1e-6) -> dict:
    """Aggregate 6-arm multi-branch evaluation records into decision-ready metrics.

    Accepts records of the canonical form:
        `{"example_id": ..., "arms": dict[str, NoteArmScores], "metadata": {...}}`
    as well as `"branches"` / `"branch_scores"` keys, direct `evaluate_note_arms` dicts,
    or JSON-serialized `asdict(...)` dicts.

    `tie_tol` treats deltas within `[-tie_tol, +tie_tol]` as ties (avoiding bf16/float
    jitter being counted as rescues or damage; see `DE-023`).
    """
    if tie_tol < 0.0:
        raise ValueError(f"tie_tol must be >= 0, got {tie_tol}")
    if not records:
        zeros = {arm: 0.0 for arm in ARM_NAMES}
        return {
            "n_examples": 0,
            "n_branches_total": 0,
            "mean_total_logprob": dict(zeros),
            "mean_first_token_logprob": dict(zeros),
            "mean_token_logprob": dict(zeros),
            "mean_log_gain_vs_local": 0.0,
            "mean_log_gain_vs_literal": 0.0,
            "mean_log_gain_full_vs_local": 0.0,
            "mean_log_gain_full_plus_note_vs_full": 0.0,
            "mean_log_gain_vs_swapped": 0.0,
            "mean_first_token_gain_vs_local": 0.0,
            "mean_first_token_gain_vs_literal": 0.0,
            "background_recovery_ratio": 0.0,
            "both_branches_improve_vs_local_count": 0,
            "both_branches_improve_vs_local_rate": 0.0,
            "both_branches_improve_vs_literal_count": 0,
            "both_branches_improve_vs_literal_rate": 0.0,
            "both_branches_improve_vs_swapped_count": 0,
            "both_branches_improve_vs_swapped_rate": 0.0,
            "rescues_vs_local": 0,
            "damage_vs_local": 0,
            "ties_vs_local": 0,
            "net_rescues_vs_local": 0,
            "net_outcome_rate_vs_local": 0.0,
            "rescues_vs_literal": 0,
            "damage_vs_literal": 0,
            "ties_vs_literal": 0,
            "net_rescues_vs_literal": 0,
            "net_outcome_rate_vs_literal": 0.0,
            "example_rescues_vs_local": 0,
            "example_damage_vs_local": 0,
            "example_net_rescues_vs_local": 0,
            "example_rescues_vs_literal": 0,
            "example_damage_vs_literal": 0,
            "example_net_rescues_vs_literal": 0,
            "swap_delta_edited_branch": 0.0,
            "swap_delta_unedited_branch": 0.0,
            "targeted_swap_specificity": 0.0,
            "swap_delta_edited_first_token": 0.0,
            "swap_delta_unedited_first_token": 0.0,
        }

    arm_totals: dict[str, list[float]] = {arm: [] for arm in ARM_NAMES}
    arm_firsts: dict[str, list[float]] = {arm: [] for arm in ARM_NAMES}
    arm_means: dict[str, list[float]] = {arm: [] for arm in ARM_NAMES}

    gains_vs_local: list[float] = []
    gains_vs_literal: list[float] = []
    gains_full_vs_local: list[float] = []
    gains_full_plus_note_vs_full: list[float] = []
    gains_vs_swapped: list[float] = []
    first_gains_vs_local: list[float] = []
    first_gains_vs_literal: list[float] = []

    both_local = 0
    both_literal = 0
    both_swapped = 0

    rescues_local = 0
    damage_local = 0
    ties_local = 0

    rescues_literal = 0
    damage_literal = 0
    ties_literal = 0

    ex_rescues_local = 0
    ex_damage_local = 0
    ex_rescues_literal = 0
    ex_damage_literal = 0

    swap_edited: list[float] = []
    swap_unedited: list[float] = []
    swap_edited_first: list[float] = []
    swap_unedited_first: list[float] = []

    n_examples = len(records)
    n_branches_total = 0

    for rec in records:
        branch_arms, edited_id, unedited_id = _parse_eval_record(rec)
        branch_list = list(branch_arms.values())
        n_branches_total += len(branch_list)

        ex_local_deltas: list[float] = []
        ex_literal_deltas: list[float] = []
        ex_swap_deltas: list[float] = []

        for arm_scores in branch_list:
            for arm in ARM_NAMES:
                sc: ContinuationScore = getattr(arm_scores, arm)
                arm_totals[arm].append(sc.total_logprob)
                arm_firsts[arm].append(sc.first_token_logprob)
                arm_means[arm].append(sc.mean_logprob)

            d_local = arm_scores.note_matched.total_logprob - arm_scores.local_only.total_logprob
            d_literal = (
                arm_scores.note_matched.total_logprob - arm_scores.literal_excerpt.total_logprob
            )
            d_full = arm_scores.full_context.total_logprob - arm_scores.local_only.total_logprob
            d_fpn = (
                arm_scores.full_plus_note.total_logprob - arm_scores.full_context.total_logprob
            )
            d_swap = arm_scores.note_matched.total_logprob - arm_scores.note_swapped.total_logprob

            gains_vs_local.append(d_local)
            gains_vs_literal.append(d_literal)
            gains_full_vs_local.append(d_full)
            gains_full_plus_note_vs_full.append(d_fpn)
            gains_vs_swapped.append(d_swap)

            first_gains_vs_local.append(
                arm_scores.note_matched.first_token_logprob
                - arm_scores.local_only.first_token_logprob
            )
            first_gains_vs_literal.append(
                arm_scores.note_matched.first_token_logprob
                - arm_scores.literal_excerpt.first_token_logprob
            )

            ex_local_deltas.append(d_local)
            ex_literal_deltas.append(d_literal)
            ex_swap_deltas.append(d_swap)

            if d_local > tie_tol:
                rescues_local += 1
            elif d_local < -tie_tol:
                damage_local += 1
            else:
                ties_local += 1

            if d_literal > tie_tol:
                rescues_literal += 1
            elif d_literal < -tie_tol:
                damage_literal += 1
            else:
                ties_literal += 1

        if all(d > tie_tol for d in ex_local_deltas):
            both_local += 1
        if all(d > tie_tol for d in ex_literal_deltas):
            both_literal += 1
        if all(d > tie_tol for d in ex_swap_deltas):
            both_swapped += 1

        ex_sum_local = sum(ex_local_deltas)
        if ex_sum_local > tie_tol:
            ex_rescues_local += 1
        elif ex_sum_local < -tie_tol:
            ex_damage_local += 1

        ex_sum_literal = sum(ex_literal_deltas)
        if ex_sum_literal > tie_tol:
            ex_rescues_literal += 1
        elif ex_sum_literal < -tie_tol:
            ex_damage_literal += 1

        if edited_id in branch_arms:
            ed = branch_arms[edited_id]
            swap_edited.append(
                ed.note_matched.total_logprob - ed.note_swapped.total_logprob
            )
            swap_edited_first.append(
                ed.note_matched.first_token_logprob - ed.note_swapped.first_token_logprob
            )
        if unedited_id in branch_arms and unedited_id != edited_id:
            un = branch_arms[unedited_id]
            swap_unedited.append(
                un.note_matched.total_logprob - un.note_swapped.total_logprob
            )
            swap_unedited_first.append(
                un.note_matched.first_token_logprob - un.note_swapped.first_token_logprob
            )

    mean_gain_local = _mean(gains_vs_local)
    mean_gain_full = _mean(gains_full_vs_local)
    recovery_ratio = (
        float(mean_gain_local / mean_gain_full) if abs(mean_gain_full) > 1e-12 else 0.0
    )
    mean_swap_edited = _mean(swap_edited)
    mean_swap_unedited = _mean(swap_unedited)

    return {
        "n_examples": int(n_examples),
        "n_branches_total": int(n_branches_total),
        "mean_total_logprob": {arm: _mean(arm_totals[arm]) for arm in ARM_NAMES},
        "mean_first_token_logprob": {arm: _mean(arm_firsts[arm]) for arm in ARM_NAMES},
        "mean_token_logprob": {arm: _mean(arm_means[arm]) for arm in ARM_NAMES},
        "mean_log_gain_vs_local": mean_gain_local,
        "mean_log_gain_vs_literal": _mean(gains_vs_literal),
        "mean_log_gain_full_vs_local": mean_gain_full,
        "mean_log_gain_full_plus_note_vs_full": _mean(gains_full_plus_note_vs_full),
        "mean_log_gain_vs_swapped": _mean(gains_vs_swapped),
        "mean_first_token_gain_vs_local": _mean(first_gains_vs_local),
        "mean_first_token_gain_vs_literal": _mean(first_gains_vs_literal),
        "background_recovery_ratio": recovery_ratio,
        "both_branches_improve_vs_local_count": int(both_local),
        "both_branches_improve_vs_local_rate": float(both_local / n_examples),
        "both_branches_improve_vs_literal_count": int(both_literal),
        "both_branches_improve_vs_literal_rate": float(both_literal / n_examples),
        "both_branches_improve_vs_swapped_count": int(both_swapped),
        "both_branches_improve_vs_swapped_rate": float(both_swapped / n_examples),
        "rescues_vs_local": int(rescues_local),
        "damage_vs_local": int(damage_local),
        "ties_vs_local": int(ties_local),
        "net_rescues_vs_local": int(rescues_local - damage_local),
        "net_outcome_rate_vs_local": float(
            (rescues_local - damage_local) / max(1, n_branches_total)
        ),
        "rescues_vs_literal": int(rescues_literal),
        "damage_vs_literal": int(damage_literal),
        "ties_vs_literal": int(ties_literal),
        "net_rescues_vs_literal": int(rescues_literal - damage_literal),
        "net_outcome_rate_vs_literal": float(
            (rescues_literal - damage_literal) / max(1, n_branches_total)
        ),
        "example_rescues_vs_local": int(ex_rescues_local),
        "example_damage_vs_local": int(ex_damage_local),
        "example_net_rescues_vs_local": int(ex_rescues_local - ex_damage_local),
        "example_rescues_vs_literal": int(ex_rescues_literal),
        "example_damage_vs_literal": int(ex_damage_literal),
        "example_net_rescues_vs_literal": int(ex_rescues_literal - ex_damage_literal),
        "swap_delta_edited_branch": mean_swap_edited,
        "swap_delta_unedited_branch": mean_swap_unedited,
        "targeted_swap_specificity": float(mean_swap_edited - mean_swap_unedited),
        "swap_delta_edited_first_token": _mean(swap_edited_first),
        "swap_delta_unedited_first_token": _mean(swap_unedited_first),
    }
