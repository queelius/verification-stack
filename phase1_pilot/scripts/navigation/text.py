"""Index the plain article bodies, titles and editorial subject paths for EXP-066."""

from __future__ import annotations

import hashlib
import math
import re
import tarfile
from collections import Counter
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from urllib.parse import unquote

import numpy as np

from .archive import ARCHIVE, SHA256, Graph, _rows

TEXT_URL = "https://snap.stanford.edu/data/wikispeedia/wikispeedia_articles_plaintext.tar.gz"
TEXT_SHA = "8e43d12822d05746a59f7de8987ffd6eafa57d248303d1c02cfe85b519359dc1"
TEXT_PATH = Path("runs/navigation/articles.tar.gz")
WORD = re.compile(r"[^\W_]{2,}", re.UNICODE)
PARA = re.compile(r"\n[ \t]*\n+")
Vector = dict[int, float]
Feature = TypeVar("Feature")


def terms(document: str) -> list[str]:
    return WORD.findall(document.casefold())


def strip_preamble(doc: str) -> tuple[str, bool]:
    parts = PARA.split(doc.replace("\r\n", "\n").strip(), maxsplit=3)
    for i, part in enumerate(parts[:3]):
        if "Schools Wikipedia Selection" in part:
            return "\n\n".join(parts[i + 1:]), True
    if parts and parts[0].startswith("#copyright"):
        return "\n\n".join(parts[2:]), False
    return doc, False


def body_terms(g: Graph, path: Path, stats: Counter[str], expected: str = TEXT_SHA
               ) -> Iterator[tuple[int, list[str]]]:
    files = {"plaintext_articles/" + s + ".txt": i for i, s in enumerate(g.names)}
    found = set()
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Article archive hash mismatch")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r|gz") as tf:
            for member in tf:
                if member.name not in files:
                    continue
                idx = files[member.name]
                if idx in found or not member.isfile() or member.size > 8_000_000:
                    raise ValueError("Duplicate or invalid article")
                found.add(idx)
                fp = tf.extractfile(member)
                if fp is None:
                    raise ValueError("Missing article")
                with fp:
                    doc, header = strip_preamble(fp.read().decode("utf-8"))
                tokens = terms(doc)
                stats["headers_removed"] += header
                stats["body_tokens"] += len(tokens)
                stats["uncompressed_bytes"] += member.size
                stats["nonempty"] += bool(tokens)
                yield idx, tokens
    stats["missing_or_empty"] = len(files) - stats["nonempty"]
    if stats["missing_or_empty"] > .05 * len(files):
        raise ValueError("Insufficient text coverage")


def categories(g: Graph, path: Path = ARCHIVE, expected: str = SHA256) -> list[set[str]]:
    by_name = {name: i for i, name in enumerate(g.names)}
    cats: list[set[str]] = [set() for _ in g.names]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Category archive hash mismatch")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as tf:
            for name, category in _rows(tf, "categories.tsv"):
                if name in by_name and category:
                    cats[by_name[name]].add(category)
    return cats


def jaccard(a: AbstractSet[Feature], b: AbstractSet[Feature]) -> float:
    intersection = len(a & b)
    return intersection / (len(a) + len(b) - intersection) if intersection else 0.


def normalize(counts: Counter[int], idf: Sequence[float]) -> Vector:
    w = {i: (1. + math.log(n)) * idf[i] for i, n in counts.items()}
    norm = math.sqrt(math.fsum(x * x for x in w.values()))
    return {k: x / norm for k, x in w.items()}


def gram(docs: list[Vector], width: int) -> np.ndarray:
    from scipy.sparse import csr_matrix

    pointers = np.cumsum([0, *map(len, docs)])
    size = int(pointers[-1])
    ix = np.fromiter((k for doc in docs for k in doc), dtype=np.int32, count=size)
    val = np.fromiter((x for doc in docs for x in doc.values()), dtype=np.float64, count=size)
    x = csr_matrix((val, ix, pointers), shape=(len(docs), width))
    return (x @ x.T).toarray()


@dataclass
class TextIndex:
    docs: list[Vector]
    titles: list[Vector]
    dots: np.ndarray
    stats: dict[str, int]

    def score(self, v: int, t: int) -> tuple[float, float, float]:
        x, y = self.docs[v], self.docs[t]
        title = math.fsum(w * x.get(i, 0.) for i, w in self.titles[t].items())
        dot = float(self.dots[v, t])
        a, b = float(self.dots[v, v]), float(self.dots[t, t])
        residual = dot
        for i in self.titles[v].keys() | self.titles[t].keys():
            f, h = x.get(i, 0.), y.get(i, 0.)
            a -= f * f
            b -= h * h
            residual -= f * h
        masked = (max(0., residual) / math.sqrt(a * b)
                  if min(a, b, residual) > 1e-12 else 0.)
        return dot, masked, title


def make_index(names: tuple[str, ...], rows: Iterator[tuple[int, list[str]]],
               stats: Counter[str]) -> TextIndex:
    vocab: dict[str, int] = {}

    def encode(words: list[str]) -> Counter[int]:
        return Counter(vocab.setdefault(s, len(vocab)) for s in words)

    counts: list[Counter[int]] = [Counter() for _ in names]
    freq: Counter[int] = Counter()
    for i, words in rows:
        counts[i] = encode(words)
        freq.update(counts[i].keys())
    titles = [encode(terms(unquote(s))) for s in names]
    n = len(names)
    idf = [1. + math.log((n + 1) / (freq[i] + 1)) for i in range(len(vocab))]
    stats["vocabulary_including_titles"] = len(vocab)
    stats["body_nonzeros"] = sum(map(len, counts))
    stats["title_nonzeros"] = sum(map(len, titles))
    docs = [normalize(c, idf) for c in counts]
    del counts
    matrix = gram(docs, len(vocab))
    stats["pair_matrix_bytes"] = int(matrix.nbytes)
    return TextIndex(docs, [normalize(c, idf) for c in titles], matrix, dict(stats))
