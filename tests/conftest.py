from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from docs_rag_agent.assistant import Assistant
from docs_rag_agent.config import Settings
from docs_rag_agent.ingest import chunk_document
from docs_rag_agent.llm import Reply
from docs_rag_agent.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
COMPANY = ROOT / "data" / "company"
FEES = ROOT / "data" / "fees.json"


class ScriptedLLM:
    """Model for tests: it returns the replies of a list and keeps the messages that it received."""

    label = "scripted"

    def __init__(self, *replies: Reply | str | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply:
        self.calls.append({"messages": [dict(message) for message in messages], "tools": tools})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Reply(reply) if isinstance(reply, str) else reply


@pytest.fixture(scope="session")
def company() -> Retriever:
    """Index of the sample documents, shared by the tests that only read it."""
    files = sorted(path for path in COMPANY.iterdir() if path.suffix in (".md", ".pdf"))
    return Retriever([chunk for path in files for chunk in chunk_document(path.name, path.read_bytes())])


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(database=tmp_path / "test.sqlite3")


@pytest.fixture
def assistant(settings: Settings) -> Assistant:
    return Assistant(settings)
