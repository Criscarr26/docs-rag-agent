"""Measure the search, the refusals and, if it is requested, the written answers."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from .agent import run_agent
from .llm import LLM
from .rag import ask
from .retrieval import METHODS, Retriever


def load_questions(path: Path, retriever: Retriever) -> dict[str, list[dict[str, Any]]]:
    """Read the questions and check that every gold section exists in the index."""
    data = json.loads(path.read_text(encoding="utf-8"))
    sections = {f"{chunk.document} > {chunk.section}" for chunk in retriever.chunks}
    for name in ("development", "test"):
        for item in data[name]:
            missing = set(item["gold"]) - sections
            if missing:
                raise ValueError(f"The index does not contain {sorted(missing)}. Index the sample documents first")
    return {"development": data["development"], "test": data["test"]}


def search_metrics(retriever: Retriever, questions: list[dict[str, Any]], k: int, threshold: float) -> dict[str, Any]:
    """Recall and MRR use the questions with an answer; the refusals use all of them."""
    answerable = [item for item in questions if item["gold"]]
    metrics: dict[str, Any] = {}
    for method in METHODS:
        ranks, accepted, rejected = [], 0, 0
        for item in questions:
            hits = retriever.search(item["question"], k, method)
            enough = max((hit.evidence for hit in hits), default=0.0) >= threshold
            if not item["gold"]:
                rejected += not enough
                continue
            accepted += enough
            found = [f"{hit.chunk.document} > {hit.chunk.section}" in item["gold"] for hit in hits]
            ranks.append(found.index(True) + 1 if True in found else 0)
        metrics[method] = {
            "recall@1": round(sum(rank == 1 for rank in ranks) / len(answerable), 3),
            f"recall@{k}": round(sum(rank > 0 for rank in ranks) / len(answerable), 3),
            "mrr": round(sum(1 / rank for rank in ranks if rank) / len(answerable), 3),
            "answerable_accepted": f"{accepted}/{len(answerable)}",
            "unanswerable_rejected": f"{rejected}/{len(questions) - len(answerable)}",
            "misses": [item["question"] for item, rank in zip(answerable, ranks, strict=True) if not rank],
        }
    return metrics


def choose_threshold(
    retriever: Retriever, questions: list[dict[str, Any]], k: int
) -> tuple[float, list[dict[str, Any]]]:
    """Choose the evidence threshold with the development questions only.

    It is the highest one that does not reject any question with an answer. The two errors are not equal:
    the model can still refuse a question that passes, but nothing recovers a question rejected by mistake.
    """
    rows, best = [], 0.0
    for step in range(5, 100, 5):
        threshold = step / 100
        result = search_metrics(retriever, questions, k, threshold)["hybrid"]
        accepted, total = map(int, result["answerable_accepted"].split("/"))
        rejected, negatives = map(int, result["unanswerable_rejected"].split("/"))
        rows.append({"threshold": threshold, "accepted": f"{accepted}/{total}", "rejected": f"{rejected}/{negatives}"})
        if accepted == total:
            best = threshold
    return best, rows


def is_correct(text: str, expected: list[str]) -> bool:
    """Every expected text must appear as complete words. It is an approximate check, not a human review."""
    plain = text.lower().replace("**", "")
    return all(
        any(re.search(rf"(?<![\w.,]){re.escape(option.lower())}(?!\w|[.,]\d)", plain) for option in group.split("|"))
        for group in expected
    )


def answer_metrics(
    retriever: Retriever,
    llm: LLM,
    questions: list[dict[str, Any]],
    k: int,
    threshold: float,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    """Write the answer of every question with the model and compare it with the expected texts."""
    details = []
    for number, item in enumerate(questions, 1):
        start = time.perf_counter()
        result = ask(item["question"], retriever, llm, (), k, threshold)
        answered = not result.refused and is_correct(result.text, item["expected"])
        correct = answered if item["gold"] else result.refused
        cited = {f"{citation['document']} > {citation['section']}" for citation in result.citations}
        details.append(
            {
                "question": item["question"],
                "answerable": bool(item["gold"]),
                "answer": result.text,
                "refused": result.refused,
                "correct": correct,
                "cites_gold": bool(cited & set(item["gold"])),
                "model_called": any(step["type"] == "model" for step in result.trace),
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        progress(f"{number}/{len(questions)} {'ok ' if details[-1]['correct'] else 'BAD'} {item['question']}")
    answerable = [row for row in details if row["answerable"]]
    others = [row for row in details if not row["answerable"]]
    called = [row["seconds"] for row in details if row["model_called"]]
    return {
        "engine": llm.label,
        "correct_answers": f"{sum(row['correct'] for row in answerable)}/{len(answerable)}",
        "answers_citing_the_right_section": f"{sum(row['cites_gold'] for row in answerable)}/{len(answerable)}",
        "correct_refusals": f"{sum(row['correct'] for row in others)}/{len(others)}",
        "mean_seconds_with_model": round(sum(called) / len(called), 1) if called else 0,
        "details": details,
    }


def agent_metrics(
    retriever: Retriever,
    llm: LLM,
    path: Path,
    fees: Path,
    k: int,
    threshold: float,
    max_steps: int,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    """Run the tasks of the agent and check the tool that it used and the text of its answer."""
    data = json.loads(path.read_text(encoding="utf-8"))
    today = date.fromisoformat(data["today"])
    details = []
    for number, task in enumerate(data["tasks"], 1):
        start = time.perf_counter()
        result = run_agent(task["question"], retriever, llm, fees, (), k, threshold, max_steps, today)
        calls = [step for step in result.trace if step["type"] == "tool"]
        used = {step["name"] for step in calls if "error" not in step["result"]} - {"search_documents"}
        answered = not result.refused and is_correct(result.text, task["expected"])
        details.append(
            {
                "question": task["question"],
                "expected_tool": task["tool"],
                "calls": [{"name": step["name"], "arguments": step["arguments"]} for step in calls],
                "right_tool": used == ({task["tool"]} if task["tool"] else set()),
                "answer": result.text,
                "correct": answered if task["expected"] else result.refused,
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        progress(f"{number}/{len(data['tasks'])} {'ok ' if details[-1]['correct'] else 'BAD'} {task['question']}")
    return {
        "engine": llm.label,
        "right_tool": f"{sum(row['right_tool'] for row in details)}/{len(details)}",
        "correct": f"{sum(row['correct'] for row in details)}/{len(details)}",
        "mean_seconds": round(sum(row["seconds"] for row in details) / len(details), 1),
        "details": details,
    }
