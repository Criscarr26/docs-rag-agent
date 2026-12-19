"""BM25, vector search and their fusion.

The embeddings are dense vectors made with TF-IDF and a truncated SVD (latent semantic
analysis) fitted on the indexed documents. They need no download and are reproducible, but
they only know the words of those documents. The 64 dimensions gave the best results with the
development questions.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import Chunk

METHODS = ("bm25", "vector", "hybrid")
STOPWORDS = frozenset(
    """
    a about after all also am an and any are as at be been before being but by can could did do does doing for
    from get give had has have having he her here his how i if in into is it its just me more my no not of on
    or our out she should so some than that the their them then there these they this those to too up us was
    we were what when where which while who whom whose why will with would you your yours tell please know
    need want
    """.split()  # noqa: SIM905 - a list with one word per line is harder to read
)


def stem(word: str) -> str:
    """Remove the most common English endings. It is a light rule, not a complete stemmer."""
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("sses", "shes", "ches", "xes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for ending in ("ing", "ed"):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and re.search(r"[aeiouy]", word[: -len(ending)]):
            word = word[: -len(ending)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
                word = word[:-1]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def tokenize(text: str) -> list[str]:
    plain = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
    return [stem(word) for word in re.findall(r"[a-z0-9]+", plain) if word not in STOPWORDS]


class BM25:
    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.counts = [Counter(document) for document in documents]
        self.lengths = np.array([len(document) for document in documents], dtype=float)
        self.average = float(self.lengths.mean()) if len(documents) else 0.0
        frequency = Counter(term for counts in self.counts for term in counts)
        total = len(documents)
        self.idf = {term: math.log(1 + (total - n + 0.5) / (n + 0.5)) for term, n in frequency.items()}
        self.unknown_idf = math.log(1 + (total + 0.5) / 0.5)

    def scores(self, query: Sequence[str]) -> np.ndarray:
        result = np.zeros(len(self.counts))
        for term in set(query):
            if term not in self.idf:
                continue
            for index, counts in enumerate(self.counts):
                times = counts.get(term, 0)
                if times:
                    length = 1 - self.b + self.b * self.lengths[index] / self.average
                    result[index] += self.idf[term] * times * (self.k1 + 1) / (times + self.k1 * length)
        return result


class LsaEmbedder:
    """Fit on the corpus and turn any text into a unit vector."""

    def __init__(self, texts: Sequence[str], dimensions: int = 64) -> None:
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, sublinear_tf=True)
        matrix = self.vectorizer.fit_transform(texts)
        size = min(dimensions, matrix.shape[0] - 1, matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=size, random_state=0).fit(matrix) if size >= 2 else None

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        vectors = self.svd.transform(matrix) if self.svd else matrix.toarray()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 1e-12)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    evidence: float


class Retriever:
    """Immutable index: a change in the documents creates a new one."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        tokens = [tokenize(chunk.searchable) for chunk in self.chunks]
        self.terms = [set(document) for document in tokens]
        self.bm25 = BM25(tokens)
        self.embedder = self.vectors = None
        if any(tokens):
            texts = [chunk.searchable for chunk in self.chunks]
            self.embedder = LsaEmbedder(texts)
            self.vectors = self.embedder.embed(texts)

    def _ranking(self, scores: np.ndarray) -> list[int]:
        return [int(index) for index in np.argsort(-scores, kind="stable") if scores[index] > 1e-9]

    def evidence(self, query: Sequence[str], index: int) -> float:
        """Share of the question, weighted by how rare each word is, that appears in the chunk.

        A word that no document contains counts as the rarest one, so a question about another
        topic gets a low value even when it shares common words with the documents.
        """
        weights = {term: self.bm25.idf.get(term, self.bm25.unknown_idf) for term in set(query)}
        total = sum(weights.values())
        return sum(weight for term, weight in weights.items() if term in self.terms[index]) / total if total else 0.0

    def search(self, question: str, k: int = 4, method: str = "hybrid") -> list[Hit]:
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        query = tokenize(question)
        if not query or self.embedder is None:
            return []
        rankings: list[list[int]] = []
        scores = np.zeros(len(self.chunks))
        if method in ("bm25", "hybrid"):
            scores = self.bm25.scores(query)
            rankings.append(self._ranking(scores))
        if method in ("vector", "hybrid"):
            scores = self.vectors @ self.embedder.embed([question])[0]
            rankings.append(self._ranking(scores))
        if method == "hybrid":
            # Reciprocal rank fusion: it combines positions, so both scales do not need to agree.
            scores = np.zeros(len(self.chunks))
            for ranking in rankings:
                for position, index in enumerate(ranking, 1):
                    scores[index] += 1 / (60 + position)
        best = self._ranking(scores)[:k]
        return [Hit(self.chunks[index], float(scores[index]), self.evidence(query, index)) for index in best]
