from __future__ import annotations

import json

import httpx
import pytest

from docs_rag_agent.config import Settings
from docs_rag_agent.llm import LLMError, OfflineClient, OllamaClient, build_llm


def client(handler) -> OllamaClient:
    return OllamaClient("http://127.0.0.1:11434", "test-model", 5, httpx.MockTransport(handler))


def test_the_request_is_reproducible_and_complete():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content), path=request.url.path)
        return httpx.Response(200, json={"message": {"content": " Hello "}})

    reply = client(handler).chat([{"role": "user", "content": "Hi"}], [{"type": "function"}])
    assert (reply.text, reply.tool_calls) == ("Hello", [])
    assert (seen["path"], seen["model"], seen["stream"]) == ("/api/chat", "test-model", False)
    assert (seen["options"]["temperature"], seen["options"]["seed"]) == (0, 7)
    assert seen["tools"] == [{"type": "function"}]


def test_tool_calls_are_read():
    message = {"content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "1+1"}}}]}
    reply = client(lambda _: httpx.Response(200, json={"message": message})).chat([])
    assert (reply.tool_calls[0].name, reply.tool_calls[0].arguments) == ("calculator", {"expression": "1+1"})


def fail(error: Exception):
    def handler(_: httpx.Request) -> httpx.Response:
        raise error

    return handler


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (fail(httpx.ConnectError("refused")), "not running"),
        (fail(httpx.ReadTimeout("slow")), "too long"),
        (fail(httpx.ReadError("cut")), "connection"),
        (lambda _: httpx.Response(404, json={"error": "model not found"}), "ollama pull test-model"),
        (lambda _: httpx.Response(500), "error 500"),
        (lambda _: httpx.Response(200, text="not json"), "unexpected format"),
        (lambda _: httpx.Response(200, json={"message": {"tool_calls": [{}]}}), "unexpected format"),
        (lambda _: httpx.Response(200, json=[]), "unexpected format"),
    ],
)
def test_failures_have_a_clear_message(handler, message):
    with pytest.raises(LLMError, match=message):
        client(handler).chat([{"role": "user", "content": "Hi"}])


def test_the_engine_is_chosen_by_configuration():
    assert isinstance(build_llm("offline", "", "", 1), OfflineClient)
    assert build_llm("ollama", "http://127.0.0.1:1", "some-model", 1).label == "ollama:some-model"


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("DRA_LLM", "ollama")
    monkeypatch.setenv("DRA_TOP_K", "6")
    assert (Settings.from_env().llm, Settings.from_env().top_k) == ("ollama", 6)
    assert Settings.from_env(llm="offline").llm == "offline"


@pytest.mark.parametrize(
    ("variable", "value"), [("DRA_LLM", "other"), ("DRA_TOP_K", "many"), ("DRA_TOP_K", "0"), ("DRA_MIN_EVIDENCE", "2")]
)
def test_invalid_settings_are_rejected(monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=variable):
        Settings.from_env()
