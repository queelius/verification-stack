"""Equal-size self-supervision from observed directed pairs. No path label in the loss."""

from __future__ import annotations

import hashlib
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

SOURCES = ("clicks", "local_shuffle", "click_shuffle", "links", "link_shuffle")
SEEDS = tuple(range(691, 696))


@dataclass(frozen=True)
class Config:
    batch: int = 512
    rank: int = 32
    negatives: int = 8
    epochs: int = 10
    lr: float = .01
    keep_final: bool = False


@dataclass
class Fit:
    source: np.ndarray
    context: np.ndarray
    history: list[float]


def shuffle_destinations(pairs: np.ndarray, rng: np.random.Generator,
                         pages: np.ndarray | None = None) -> np.ndarray:
    result = pairs.copy()
    if pages is None:
        rng.shuffle(result[:, 1])
    else:
        order = np.argsort(pages, kind="stable")
        for ids in np.split(order, np.flatnonzero(np.diff(pages[order])) + 1):
            result[ids, 1] = rng.permutation(pairs[ids, 1])
        if Counter(zip(pages, pairs[:, 1])) != Counter(zip(pages, result[:, 1])):
            raise ValueError("Altered within-page margin")
    if (not np.array_equal(pairs[:, 0], result[:, 0]) or
            not np.array_equal(np.sort(pairs[:, 1]), np.sort(result[:, 1]))):
        raise ValueError("Altered pair margins")
    return result


def sample(events: np.ndarray, links: np.ndarray, seed: int, condition: str, batch: int = 512
           ) -> np.ndarray:
    if condition not in SOURCES:
        raise ValueError("Unknown source")
    n = min(len(events), len(links)) // batch * batch
    if not n:
        raise ValueError("No complete batch")
    clicks = condition in SOURCES[:3]
    data = events if clicks else links
    rng = np.random.default_rng(seed)
    selected = data[rng.permutation(len(data))[:n]]
    pairs = selected[:, -2:].copy()
    if condition.endswith("shuffle"):
        pages = selected[:, 0] if condition == "local_shuffle" else None
        return shuffle_destinations(pairs, rng, pages)
    return pairs


def pair_stats(pairs: np.ndarray) -> dict:
    return {
        "sha256": hashlib.sha256(pairs.astype("<i4").tobytes()).hexdigest(),
        "observations": len(pairs), "distinct_pairs": len(np.unique(pairs, axis=0)),
        "sources": len(np.unique(pairs[:, 0])), "contexts": len(np.unique(pairs[:, 1])),
    }


def objective(u: torch.Tensor, v: torch.Tensor, sources: torch.Tensor,
              contexts: torch.Tensor) -> torch.Tensor:
    logits = torch.bmm(v[contexts], u[sources].unsqueeze(-1)).squeeze(-1)
    return (F.softplus(-logits[:, 0]) + F.softplus(logits[:, 1:]).sum(dim=1)).mean()


def train(pairs: np.ndarray, size: int, seed: int, cfg: Config = Config(),
          checkpoint: Path | None = None, stopping: Callable[[], bool] = lambda: False) -> Fit:
    if (not len(pairs) or (len(pairs) % cfg.batch and not cfg.keep_final)
            or pairs.min() < 0 or pairs.max() >= size):
        raise ValueError("Invalid corpus shape or index")
    data = torch.as_tensor(pairs, dtype=torch.long)
    # Sorting makes noise draws identical within a paired set of controls.
    marginal = data[:, 1].sort().values
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u, v = [torch.nn.Parameter(.1 * torch.randn(size, cfg.rank, generator=gen)) for _ in range(2)]
    opt = torch.optim.Adam((u, v), lr=cfg.lr, foreach=False)
    history: list[float] = []
    last = time.monotonic()
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != pair_stats(pairs)["sha256"]:
            raise ValueError("Checkpoint corpus mismatch")
        with torch.no_grad():
            u.copy_(state["u"])
            v.copy_(state["v"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        gen.set_state(state["generator"])
    for epoch in range(len(history), cfg.epochs):
        order = torch.randperm(len(data), generator=gen)
        noise = marginal[torch.randint(len(data), (len(data), cfg.negatives), generator=gen)]
        batch_data = data[order]
        labels = torch.cat([batch_data[:, 1:2], noise], dim=1)
        total = 0.
        for start in range(0, len(data), cfg.batch):
            ix = slice(start, start + cfg.batch)
            opt.zero_grad(set_to_none=True)
            loss = objective(u, v, batch_data[ix, 0], labels[ix])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            if not torch.isfinite(u.grad.norm() + v.grad.norm()):
                raise ValueError("Nonfinite gradient")
            opt.step()
            total += loss.item() * len(labels[ix])
        history.append(total / len(data))
        stop = stopping()
        if checkpoint is not None and (stop or time.monotonic() - last > 45):
            state = {"u": u.detach(), "v": v.detach(), "optimizer": opt.state_dict(),
                     "generator": gen.get_state(), "history": history, "digest": pair_stats(pairs)["sha256"]}
            tmp = checkpoint.with_suffix(".partial")
            torch.save(state, tmp)
            os.replace(tmp, checkpoint)
            last = time.monotonic()
        if stop:
            raise InterruptedError("Saved at epoch boundary")
    if not torch.isfinite(u.detach().norm() + v.detach().norm()):
        raise ValueError("Nonfinite fit")
    for i, weights in enumerate((u, v)):
        unused = torch.bincount(data[:, i], minlength=size) == 0
        with torch.no_grad():
            weights[unused] = 0.
    return Fit(u.detach().numpy(), v.detach().numpy(), history)


def normalized(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, where=norms > 0., out=np.zeros_like(rows))
