from __future__ import annotations

import math

import numpy as np
import pytest

from docs_rag_agent.ingest import Chunk
from docs_rag_agent.retrieval import BM25, METHODS, LsaEmbedder, Retriever, stem, tokenize


def chunk(identifier: str, text: str) -> Chunk:
    return Chunk(identifier, "doc.md", "Section", text)


def test_tokens_have_no_accents_stopwords_or_endings():
    assert tokenize("The Warranties of San Cristóbal were cancelled") == ["warranty", "san", "cristobal", "cancell"]


@pytest.mark.parametrize(("a", "b"), [("repairs", "repairing"), ("stopped", "stop"), ("boxes", "box"), ("fee", "fees")])
def test_forms_of_a_word_have_the_same_stem(a, b):
    assert stem(a) == stem(b)


def test_bm25_matches_the_formula():
    index = BM25([["gas", "leak"], ["gas", "gas", "stove", "pipe"], ["water"]])
    average = 7 / 3
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    expected = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 4 / average))
    assert index.scores(["gas"])[1] == pytest.approx(expected)
    assert index.scores(["unknown"]).tolist() == [0, 0, 0]


def test_vectors_have_unit_length(company):
    assert np.allclose(np.linalg.norm(company.vectors, axis=1), 1)
    assert company.vectors.shape[1] < len(company.embedder.vectorizer.vocabulary_)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_finds_the_right_section(company, method):
    hit = company.search("How long is the warranty on a new compressor?", method=method)[0]
    assert (hit.chunk.document, hit.chunk.section) == ("warranty-policy.md", "Parts warranty")


def test_vectors_relate_words_that_appear_together():
    """Only the first text has the word "fridge", but it connects it with "refrigerator"."""
    texts = [
        "The refrigerator and fridge are the same appliance",
        "The refrigerator needs a new gasket",
        "The stove has a yellow flame",
        "The flame of the stove must be blue",
        "Clean the stove burner",
    ]
    embedder = LsaEmbedder(texts, dimensions=2)
    similarity = embedder.embed(texts) @ embedder.embed(["fridge"])[0]
    assert similarity[:2].min() > 0.9
    assert similarity[2:].max() < 0.1


def test_hybrid_adds_the_positions_of_both_methods(company):
    question = "refund of a deposit"
    expected: dict[str, float] = {}
    for method in ("bm25", "vector"):
        for position, hit in enumerate(company.search(question, k=len(company.chunks), method=method), 1):
            expected[hit.chunk.id] = expected.get(hit.chunk.id, 0) + 1 / (60 + position)
    for hit in company.search(question, k=5, method="hybrid"):
        assert hit.score == pytest.approx(expected[hit.chunk.id])


def test_evidence_is_low_for_words_that_no_document_has(company):
    inside = company.search("warranty of a compressor")[0].evidence
    outside = max((hit.evidence for hit in company.search("warranty of a spaceship")), default=0)
    assert inside == 1
    assert outside < 0.5


@pytest.mark.parametrize("question", ["", "the of and", "???", "zzzz qqqq"])
def test_questions_without_useful_words_have_no_results(company, question):
    assert company.search(question) == []


def test_small_and_empty_indexes_work():
    assert Retriever([]).search("anything") == []
    assert Retriever([chunk("1", "the of")]).search("section") != []
    assert [hit.chunk.id for hit in Retriever([chunk("1", "gas leak")]).search("leak")] == ["1"]


def test_unknown_method_is_an_error(company):
    with pytest.raises(ValueError, match="Unknown method"):
        company.search("warranty", method="magic")
