"""The application: joins the storage, the index and the model. The API and the CLI use this class."""

from __future__ import annotations

import threading
from typing import Any

from .agent import run_agent
from .config import Settings
from .ingest import SUPPORTED, chunk_document, safe_name
from .llm import LLM, build_llm
from .rag import ask
from .retrieval import Hit, Retriever
from .store import Store


class NotFound(LookupError):
    """The document or the conversation does not exist."""


class Assistant:
    def __init__(self, settings: Settings, llm: LLM | None = None) -> None:
        self.settings = settings
        self.store = Store(settings.database)
        self.llm = llm or build_llm(settings.llm, settings.ollama_url, settings.ollama_model, settings.ollama_timeout)
        self._lock = threading.Lock()
        self._index: tuple[Any, Retriever] | None = None

    @property
    def retriever(self) -> Retriever:
        """Index in memory. It is built again only when the documents have changed."""
        with self._lock:
            signature = self.store.signature()
            if self._index is None or self._index[0] != signature:
                self._index = (signature, Retriever(self.store.chunks()))
            return self._index[1]

    def add_document(self, name: str, data: bytes) -> dict[str, Any]:
        name = safe_name(name)
        chunks = chunk_document(name, data)
        replaced = self.store.save_document(name, data, chunks)
        return {"name": name, "chunks": len(chunks), "replaced": replaced}

    def add_samples(self) -> list[dict[str, Any]]:
        folder = self.settings.sample_documents
        files = sorted(path for path in folder.iterdir() if path.suffix.lower() in SUPPORTED)
        return [self.add_document(path.name, path.read_bytes()) for path in files]

    def delete_document(self, name: str) -> None:
        if not self.store.delete_document(name):
            raise NotFound("The document does not exist")

    def search(self, question: str, k: int | None = None, method: str = "hybrid") -> list[Hit]:
        return self.retriever.search(question, k or self.settings.top_k, method)

    def answer(self, question: str, conversation: str | None = None, use_tools: bool = False) -> dict[str, Any]:
        """Answer a question and save it in its conversation. Nothing is saved when the model fails."""
        if conversation is not None and not self.store.has_conversation(conversation):
            raise NotFound("The conversation does not exist")
        history = self.store.messages(conversation) if conversation else []
        s = self.settings
        if use_tools:
            result = run_agent(
                question, self.retriever, self.llm, s.fees, history, s.top_k, s.min_evidence, s.max_steps
            )
        else:
            result = ask(question, self.retriever, self.llm, history, s.top_k, s.min_evidence)
        conversation = conversation or self.store.create_conversation(question)
        self.store.add_exchange(conversation, question, result.text, result.as_dict())
        return {**result.as_dict(), "conversation": conversation}
