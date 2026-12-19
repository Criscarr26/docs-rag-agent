from __future__ import annotations

import json

import pytest
from conftest import FEES, ROOT, ScriptedLLM

from docs_rag_agent.config import Settings
from docs_rag_agent.evaluation import (
    agent_metrics,
    answer_metrics,
    choose_threshold,
    is_correct,
    load_questions,
    search_metrics,
)
from docs_rag_agent.ingest import Chunk
from docs_rag_agent.llm import REFUSAL, OfflineClient
from docs_rag_agent.retrieval import Retriever

QUESTIONS = ROOT / "evaluation" / "questions.json"


def test_the_questions_are_valid_and_do_not_repeat(company):
    data = load_questions(QUESTIONS, company)
    assert [sum(bool(item["gold"]) for item in data[name]) for name in ("development", "test")] == [16, 30]
    assert [len(data[name]) for name in ("development", "test")] == [24, 40]
    texts = [item["question"] for items in data.values() for item in items]
    assert len(set(texts)) == len(texts)


def test_the_expected_texts_are_in_the_documents(company):
    """The expected answers come from the documents. Answers with yes or no are not literal."""
    text = {f"{chunk.document} > {chunk.section}": "" for chunk in company.chunks}
    for chunk in company.chunks:
        text[f"{chunk.document} > {chunk.section}"] += chunk.text.lower() + "\n"
    for items in load_questions(QUESTIONS, company).values():
        for item in items:
            source = "".join(text[gold] for gold in item["gold"])
            for group in item["expected"]:
                options = group.split("|")
                assert {"no", "not", "yes"} & set(options) or any(option in source for option in options), item


def test_a_question_about_a_missing_section_is_an_error(tmp_path, company):
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps({"development": [{"question": "?", "gold": ["a.md > b"]}], "test": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"a\.md > b"):
        load_questions(path, company)


def test_metrics_of_a_small_index():
    index = Retriever(
        [
            Chunk("1", "a.md", "Gas", "gas leak valve"),
            Chunk("2", "a.md", "Water", "water leak pipe pipe"),
            Chunk("3", "a.md", "Pay", "card cash"),
        ]
    )
    questions = [
        {"question": "gas valve", "gold": ["a.md > Gas"]},
        {"question": "gas leak valve", "gold": ["a.md > Water"]},
        {"question": "spaceship", "gold": []},
    ]
    result = search_metrics(index, questions, k=2, threshold=0.5)["bm25"]
    assert (result["recall@1"], result["recall@2"], result["mrr"]) == (0.5, 1.0, 0.75)
    assert (result["answerable_accepted"], result["unanswerable_rejected"]) == ("2/2", "1/1")


def test_the_threshold_in_use_comes_from_the_development_questions(company):
    chosen, sweep = choose_threshold(company, load_questions(QUESTIONS, company)["development"], 4)
    assert chosen == Settings().min_evidence
    assert next(row["accepted"] for row in sweep if row["threshold"] == chosen) == "16/16"


def test_the_published_search_results_are_reproducible(company):
    published = json.loads((ROOT / "evaluation" / "results" / "search.json").read_text(encoding="utf-8"))
    questions = load_questions(QUESTIONS, company)["test"]
    assert search_metrics(company, questions, published["k"], published["threshold"]) == published["search"]


@pytest.mark.parametrize(
    ("text", "expected", "correct"),
    [
        ("It lasts **12** months.", ["12|twelve"], True),
        ("It lasts 120 months.", ["12|twelve"], False),
        ("It costs RD$3,200.", ["3,200|3200"], True),
        ("It costs RD$3,200.50", ["3,200"], False),
        ("It is not covered.", ["not|no"], True),
        ("It is notable.", ["not|no"], False),
        ("5 days and a supervisor", ["5", "manager"], False),
    ],
)
def test_expected_texts_are_complete_words(text, expected, correct):
    assert is_correct(text, expected) is correct


def test_written_answers_are_counted(company):
    questions = [
        {
            "question": "Warranty of a new compressor?",
            "gold": ["warranty-policy.md > Parts warranty"],
            "expected": ["12"],
        },
        {
            "question": "Length of the labor warranty?",
            "gold": ["warranty-policy.md > Labor warranty"],
            "expected": ["90"],
        },
        {"question": "What is the salary of a technician?", "gold": [], "expected": []},
    ]
    llm = ScriptedLLM("It is 12 months [1].", "It is 180 days [1].", "It is 180 days [1].", REFUSAL)
    result = answer_metrics(company, llm, questions, 4, 0.15)
    assert (result["correct_answers"], result["correct_refusals"]) == ("1/2", "1/1")


def test_the_agent_tasks_can_run_offline(company):
    path = ROOT / "evaluation" / "agent_tasks.json"
    result = agent_metrics(company, OfflineClient(), path, FEES, 4, 0.15, 4)
    assert len(result["details"]) == 20
    quote = result["details"][3]
    assert (quote["right_tool"], quote["correct"]) == (True, True)
