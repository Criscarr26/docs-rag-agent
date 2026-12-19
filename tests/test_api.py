from __future__ import annotations

import re

import pytest
from conftest import ScriptedLLM
from fastapi.testclient import TestClient

from docs_rag_agent import api
from docs_rag_agent.assistant import Assistant
from docs_rag_agent.llm import LLMError

NOTE = ("note.md", b"# Filters\nEach box has 12 filters.")
QUESTION = {"question": "How many filters does each box have?"}


@pytest.fixture
def client(assistant) -> TestClient:
    return TestClient(api.create_app(assistant))


def test_complete_use(client):
    assert client.get("/health").json()["documents"] == 0
    created = client.post("/documents", files={"file": NOTE})
    assert (created.status_code, created.json()) == (201, {"name": "note.md", "chunks": 1, "replaced": False})
    assert client.post("/search", json=QUESTION).json()[0]["chunk"] == "note.md#1.1"

    first = client.post("/ask", json=QUESTION).json()
    assert "12 filters" in first["answer"]
    second = client.post("/agent", json={"question": "What is 12 * 3?", "conversation": first["conversation"]}).json()
    assert "36" in second["answer"]
    assert second["conversation"] == first["conversation"]
    assert len(client.get(f"/conversations/{first['conversation']}").json()) == 4
    assert [item["title"] for item in client.get("/conversations").json()] == [QUESTION["question"]]

    assert client.delete(f"/conversations/{first['conversation']}").status_code == 204
    assert client.get(f"/conversations/{first['conversation']}").status_code == 404
    assert client.delete("/documents/note.md").status_code == 204
    assert client.get("/documents").json() == []


def test_the_samples_can_be_loaded_twice(client):
    assert len(client.post("/documents/samples").json()) == 14
    assert all(item["replaced"] for item in client.post("/documents/samples").json())


@pytest.mark.parametrize(
    ("file", "message"),
    [
        (("virus.exe", b"MZ"), "formats"),
        (("a.pdf", b"not a pdf"), "damaged"),
        (("a.md", b" "), "empty"),
    ],
)
def test_bad_documents_are_explained(client, file, message):
    response = client.post("/documents", files={"file": file})
    assert response.status_code == 422
    assert message in response.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "  "},
        {"question": "x" * 1001},
        {"question": 5},
        {"question": "Valid question", "role": "admin"},
    ],
)
def test_invalid_questions_are_rejected(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_unknown_items_return_404(client):
    assert client.post("/ask", json={**QUESTION, "conversation": "missing"}).status_code == 404
    assert client.delete("/documents/missing.md").status_code == 404
    assert client.delete("/conversations/missing").status_code == 404


def test_a_failure_of_the_model_is_not_an_internal_error(settings):
    assistant = Assistant(settings, ScriptedLLM(LLMError("Ollama is not running")))
    assistant.add_document(*NOTE)
    response = TestClient(api.create_app(assistant)).post("/ask", json=QUESTION)
    assert (response.status_code, response.json()["detail"]) == (503, "Ollama is not running")


def test_other_web_pages_cannot_use_the_server(client):
    files = {"file": NOTE}
    assert client.post("/documents", files=files, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/documents", files=files, headers={"Origin": "null"}).status_code == 403
    assert client.get("/documents", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/documents").json() == []
    assert client.post("/documents", files=files, headers={"Origin": "http://testserver"}).status_code == 201


def test_large_requests_are_rejected_before_reading_them(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_BODY", 50)
    assert client.post("/documents", files={"file": ("a.txt", b"x" * 100)}).status_code == 413
    assert client.post("/ask", content=iter([b"{}"])).status_code == 411


def test_the_page_does_not_need_the_internet(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "default-src 'self'" in page.headers["content-security-policy"]
    files = ["/", *re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text)]
    assert len(files) == 4
    for path in files:
        response = client.get(path)
        assert response.status_code == 200
        assert not re.search(r"https?://(?!www\.w3\.org)", response.text), path
    assert not re.search(r"<script(?![^>]*src=)|\son\w+=|style=", page.text)


def test_the_page_never_inserts_html():
    script = (api.WEB / "app.js").read_text(encoding="utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", script)
