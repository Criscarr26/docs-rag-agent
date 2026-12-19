from __future__ import annotations

import pytest
from conftest import ScriptedLLM

from docs_rag_agent.__main__ import main
from docs_rag_agent.assistant import Assistant, NotFound
from docs_rag_agent.ingest import IngestError
from docs_rag_agent.llm import LLMError

NOTE = b"# Filters\nEach box has 12 filters."


def test_documents_and_conversations_survive_a_restart(settings):
    first = Assistant(settings)
    first.add_document("note.md", NOTE)
    conversation = first.answer("How many filters does each box have?")["conversation"]
    second = Assistant(settings)
    assert [document["name"] for document in second.store.documents()] == ["note.md"]
    assert [message["role"] for message in second.store.messages(conversation)] == ["user", "assistant"]
    assert second.store.messages(conversation)[1]["details"]["citations"][0]["document"] == "note.md"


def test_a_new_version_replaces_the_document_and_the_index(assistant):
    assistant.add_document("note.md", NOTE)
    assert "12 filters" in assistant.search("filters box")[0].chunk.text
    assert assistant.add_document("NOTE.md", b"# Filters\nEach box has 20 filters.")["replaced"]
    assert [hit.chunk.text for hit in assistant.search("filters box")] == ["Each box has 20 filters."]


def test_the_index_notices_changes_made_by_another_process(settings):
    server, command_line = Assistant(settings), Assistant(settings)
    assert server.search("filters box") == []
    command_line.add_document("note.md", NOTE)
    assert len(server.search("filters box")) == 1
    command_line.delete_document("note.md")
    assert server.search("filters box") == []


def test_the_index_is_reused_when_nothing_changes(assistant):
    assistant.add_document("note.md", NOTE)
    assert assistant.retriever is assistant.retriever


def test_the_same_content_is_not_indexed_twice(assistant):
    assistant.add_document("note.md", NOTE)
    with pytest.raises(IngestError, match=r"already indexed as note\.md"):
        assistant.add_document("copy.md", NOTE)
    assert len(assistant.store.documents()) == 1


def test_a_failed_document_leaves_the_previous_version(assistant):
    assistant.add_document("note.md", NOTE)
    with pytest.raises(IngestError):
        assistant.add_document("note.md", b"")
    assert len(assistant.search("filters box")) == 1


def test_nothing_is_saved_when_the_model_fails(settings):
    assistant = Assistant(settings, ScriptedLLM(LLMError("off")))
    assistant.add_document("note.md", NOTE)
    with pytest.raises(LLMError):
        assistant.answer("How many filters does each box have?")
    assert assistant.store.conversations() == []


def test_the_next_question_receives_the_history(settings):
    llm = ScriptedLLM("It has 12 filters [1].", "Yes, 12 filters [1].")
    assistant = Assistant(settings, llm)
    assistant.add_document("note.md", NOTE)
    conversation = assistant.answer("How many filters does each box have?")["conversation"]
    assistant.answer("And is that each box?", conversation)
    contents = [message["content"] for message in llm.calls[1]["messages"]]
    assert contents[1:3] == ["How many filters does each box have?", "It has 12 filters."]


def test_unknown_names_are_reported(assistant):
    with pytest.raises(NotFound):
        assistant.answer("Any question", conversation="missing")
    with pytest.raises(NotFound):
        assistant.delete_document("missing.md")


def test_the_sample_documents_are_indexed(assistant):
    results = assistant.add_samples()
    assert len(results) == 14
    assert "employee-handbook.pdf" in {result["name"] for result in results}


def test_command_line(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("DRA_LLM", raising=False)
    database = ["--database", str(tmp_path / "cli.sqlite3")]
    note = tmp_path / "note.md"
    note.write_bytes(NOTE)
    assert main([*database, "index", str(note)]) == 0
    assert main([*database, "ask", "How many filters does each box have?"]) == 0
    output = capsys.readouterr().out
    assert "1 documents and 1 chunks" in output
    assert "[1] note.md > Filters" in output
    assert "not a language model" in output
    assert main([*database, "index", str(tmp_path / "missing.md")]) == 1
    assert "Error:" in capsys.readouterr().err
