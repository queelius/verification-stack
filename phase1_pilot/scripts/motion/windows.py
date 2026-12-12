"""Pinned UCI HAR 1.0 signals. Read only the registered members, without extraction."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
INNER = "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0"
ARCHIVE = Path("runs/motion/uci-har.zip")
AXES, LENGTH, BLOCKS, ACTIVITIES = 3, 128, 16, 6
BANDS = ((1, 3), (3, 6), (6, 13), (13, 65))
SUMMARY = AXES * (1 + len(BANDS))
FEATURES = SUMMARY + AXES * BLOCKS
Float = NDArray[np.float64]
Int = NDArray[np.int64]


@dataclass(frozen=True)
class Windows:
    person: Int
    label: Int  # zero-based, only used by downstream fits, the C control and evaluation
    acceleration: Float
    gyro: Float

    def validate(self, people: int) -> None:
        n = len(self.person)
        if (self.person.shape != (n,) or self.label.shape != (n,)
                or len(np.unique(self.person)) != people or (self.person < 1).any()):
            raise ValueError("Unexpected participant split")
        for who in np.unique(self.person):
            if not np.array_equal(np.unique(self.label[self.person == who]), np.arange(ACTIVITIES)):
                raise ValueError("Incomplete activity cells")
        for data in self.acceleration, self.gyro:
            if data.shape != (n, AXES, LENGTH) or not np.isfinite(data).all():
                raise ValueError("Bad measurement")


def read_split(data: ZipFile, split: str) -> Windows:
    def read(field: str) -> Float:
        member = data.getinfo(f"UCI HAR Dataset/{split}/{field}_{split}.txt")
        if member.file_size > 24_000_000:
            raise ValueError("Oversize member")
        with data.open(member) as fp:
            return np.loadtxt(fp, dtype=np.float64, ndmin=2)

    def indices(field: str) -> Int:
        v = read(field)
        if v.shape[1] != 1 or not np.isfinite(v).all() or not np.equal(v, np.floor(v)).all():
            raise ValueError("Malformed category or person")
        return v[:, 0].astype(np.int64)

    def signals(name: str) -> Float:
        return np.stack([read(f"Inertial Signals/{name}_{axis}") for axis in "xyz"], axis=1)

    return Windows(indices("subject"), indices("y") - 1, signals("total_acc"), signals("body_gyro"))


def load(path: Path = ARCHIVE) -> tuple[Windows, Windows]:
    if path.stat().st_size > 70_000_000 or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected archive")
    with ZipFile(path) as outer:
        inner = outer.read("UCI HAR Dataset.zip")
    if hashlib.sha256(inner).hexdigest() != INNER:
        raise ValueError("Unexpected inner archive")
    with ZipFile(io.BytesIO(inner)) as data:
        train, test = (read_split(data, split) for split in ("train", "test"))
    train.validate(21)
    test.validate(9)
    if len(train.label) + len(test.label) != 10_299 or np.intersect1d(train.person, test.person).size:
        raise ValueError("Unexpected count or participant leakage")
    return train, test


def features(signal: Float) -> Float:
    """15 phase-invariant summaries, then 16 signed block means on each axis."""
    n = len(signal)
    average = signal.mean(axis=-1)
    delta = signal - average[..., None]
    blocks = delta.reshape(n, AXES, BLOCKS, -1).mean(axis=-1)
    power = np.square(np.abs(np.fft.rfft(delta, axis=-1)) / LENGTH)
    power[..., 1:-1] *= 2
    if not np.allclose(power.sum(axis=-1), signal.var(axis=-1), rtol=1e-10, atol=1e-13):
        raise ValueError("Fourier energy mismatch")
    bands = [np.log(np.sqrt(power[..., a:b].sum(axis=-1)) + 1e-8) for a, b in BANDS]
    return np.column_stack([average, *bands, blocks.reshape(n, AXES * BLOCKS)])


def simple(signal: Float) -> Float:
    return np.column_stack([signal.mean(axis=-1), np.log(signal.std(axis=-1) + 1e-8)])


def standardized(values: Float, fit_rows: Int) -> Float:
    fit = values[fit_rows]
    scale = fit.std(axis=0)
    if fit.shape[1] == FEATURES:
        # One common standard deviation per temporal axis preserves the roll symmetry.
        temporal = fit[:, SUMMARY:].reshape(len(fit), AXES, BLOCKS)
        scale[SUMMARY:] = np.repeat(temporal.std(axis=(0, 2)), BLOCKS)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Nonpositive scale")
    return (values - fit.mean(axis=0)) / scale
