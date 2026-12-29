"""In-memory Okapi BM25 over token postings. No database or model dependencies."""
import math
import re
import unicodedata
from collections import Counter, defaultdict

import jieba

from app.services.document_metadata import ranked

# Keep identifiers atomic, including mixed letters/digits, dotted numbers and leading zeros.
_TOKEN = re.compile(r"\d+(?:\.\d+)+|[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u3400-\u9fff]+")
_DASHES = str.maketrans("‐‑‒–—−", "------")
_STOP = frozenset("的 了 是 吗 呢 吧 啊 和 与 及 在 有 我 你 他 她 它 这 那 就 都 也 请 请问 an the of and is to".split())
K1, B = 1.5, 0.75


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(_DASHES)
    tokens = []
    for term in _TOKEN.findall(normalized):
        parts = jieba.cut_for_search(term, HMM=False) if not term.isascii() else (term,)
        tokens.extend(t for t in parts if t and t not in _STOP)
    return tokens


class BM25Index:
    """Immutable after construction. Each posting holds its precomputed term contribution."""

    def __init__(self, chunks):
        self._chunks = tuple(dict(c) for c in chunks)
        counts = [Counter(tokenize(c["text"])) for c in self._chunks]
        n = len(counts)
        lengths = [sum(row.values()) for row in counts]
        avg = sum(lengths) / n if n else 0
        df = Counter(term for row in counts for term in row)
        postings = defaultdict(list)
        for i, row in enumerate(counts):
            if not row:
                continue
            norm = K1 * (1 - B + B * lengths[i] / avg)
            for term, tf in row.items():
                idf = math.log1p((n - df[term] + .5) / (df[term] + .5))
                postings[term].append((i, idf * tf * (K1 + 1) / (tf + norm)))
        self._postings = dict(postings)

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        return self.search_terms(tokenize(question), top_k)

    def search_terms(self, terms: list[str], top_k: int) -> list[dict]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        scores = defaultdict(float)
        for term in sorted(set(terms)):
            for i, contribution in self._postings.get(term, ()):
                scores[i] += contribution
        order = sorted(scores, key=lambda i: (-scores[i], self._chunks[i]["id"]))
        return [ranked(self._chunks[i], rank, scores[i], "bm25")
                for rank, i in enumerate(order[:top_k], 1)]
