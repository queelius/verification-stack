"""Self-contained byte-level BPE token-healing prompt completion pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ByteLevelBPETokenizer:
    """Minimal byte-level BPE tokenizer using 'Ġ' for leading whitespace (no bare ' ' token)."""

    def __init__(self) -> None:
        self.unk_token = "<unk>"
        self.unk_token_id = 0
        self.vocab: dict[str, int] = {
            "<unk>": 0,
            "The": 1,
            "Ġcapital": 2,
            "Ġof": 3,
            "ĠFrance": 4,
            "Ġis": 5,
            "ĠPar": 6,
            "ĠParis": 7,
            "ĠParc": 8,
            "I": 9,
            "Ġlove": 10,
            "ĠNew": 11,
            "ĠYor": 12,
            "ĠYork": 13,
            "Hello": 14,
            "Ġwor": 15,
            "Ġworld": 16,
            "Ġwork": 17,
            "http": 18,
            "https": 19,
            "ĠTok": 20,
            "ĠTokyo": 21,
            "ĠBer": 22,
            "ĠBerlin": 23,
        }
        self.id_to_token: dict[int, str] = {v: k for k, v in self.vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab.get(token, self.unk_token_id)

    def convert_ids_to_tokens(self, ids: int | list[int]) -> str | list[str]:
        if isinstance(ids, int):
            return self.id_to_token[ids]
        return [self.id_to_token[i] for i in ids]

    def decode(self, token_id: int) -> str:
        return self.id_to_token[token_id].replace("Ġ", " ")


class VocabTrie:
    """Prefix trie built over raw vocabulary token strings."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self._items = sorted(vocab.items())

    def extensions(self, prefix: str) -> list[int]:
        return [tid for tok, tid in self._items if tok.startswith(prefix)]


def heal_tail_tokens(
    prompt_ids: list[list[int]],
    tokenizer: ByteLevelBPETokenizer,
    trie: VocabTrie,
) -> list[list[int]]:
    """Query the vocabulary trie using each tail ID's raw vocabulary entry directly."""
    inv_vocab = {tid: tok for tok, tid in tokenizer.get_vocab().items()}
    candidates_per_prompt: list[list[int]] = []
    for seq in prompt_ids:
        tail_id = seq[-1]
        raw_prefix = inv_vocab[tail_id]
        matches = trie.extensions(raw_prefix)
        candidates_per_prompt.append(matches if len(matches) > 1 else [tail_id])
    return candidates_per_prompt


def score_healed_prompts(prompts: list[tuple[list[int], int]]) -> dict[str, Any]:
    tokenizer = ByteLevelBPETokenizer()
    trie = VocabTrie(tokenizer.get_vocab())
    # Deterministic next-token LM scores preferring the full semantic completion when allowed by healing
    lm_logprobs = {
        6: -2.4, 7: -0.2, 8: -1.6,
        12: -2.5, 13: -0.1,
        15: -2.2, 16: -0.15, 17: -1.4,
        18: -1.9, 19: -0.3,
        20: -2.3, 21: -0.2,
        22: -2.1, 23: -0.25,
    }
    cand_lists = heal_tail_tokens([p for p, _ in prompts], tokenizer, trie)
    correct = 0
    healed_count = 0
    for cands, (_, target_id) in zip(cand_lists, prompts):
        if len(cands) > 1:
            healed_count += 1
        chosen = max(cands, key=lambda tid: lm_logprobs.get(tid, -9.0))
        if chosen == target_id:
            correct += 1
    n = len(prompts)
    return {
        "n_prompts": n,
        "healed_prompt_fraction": round(healed_count / n, 6),
        "healed_completion_accuracy": round(correct / n, 6),
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    prompts = [([1, 2, 3, 4, 5, 6], 7), ([9, 10, 11, 12], 13), ([14, 15], 16), ([18], 19)]
    result = score_healed_prompts(prompts)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
