"""Reusable per-condition BM25 index."""
import re

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class BM25Retriever:
    def __init__(self, passages: list[dict]):
        self.passages = list(passages)
        corpus = [tokenize(p["title"] + " " + p["text"]) for p in passages]
        self.index = BM25Okapi(corpus) if any(corpus) else None

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """Return up to k passages, breaking ties by original input order."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        if self.index is None:
            return self.passages[:k]
        scores = self.index.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [self.passages[i] for i in order[:k]]
