"""HTTP API and web page. It is designed for one person on their own computer."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__
from .assistant import Assistant, NotFound
from .config import Settings
from .ingest import MAX_BYTES, IngestError
from .llm import LLMError

WEB = Path(__file__).parent / "web"
MAX_BODY = MAX_BYTES + 64 * 1024
LOCAL_HOSTS = ["127.0.0.1", "localhost", "testserver"]
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    k: int = Field(4, ge=1, le=20)
    method: Literal["bm25", "vector", "hybrid"] = "hybrid"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    conversation: str | None = None


def create_app(assistant: Assistant | None = None) -> FastAPI:
    assistant = assistant or Assistant(Settings.from_env())
    # The interactive documentation of FastAPI loads files from a CDN, so it is disabled. /openapi.json is available.
    app = FastAPI(title="Docs RAG Agent", version=__version__, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        """Limit the size of the requests and reject those that come from other web pages."""
        error = None
        if request.method in ("POST", "DELETE"):
            origin = request.headers.get("origin")
            length = request.headers.get("content-length", "")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                error = (403, "Requests from other sites are not allowed")
            elif "transfer-encoding" in request.headers:
                error = (411, "The request must declare its size")
            elif length.isdigit() and int(length) > MAX_BODY:
                error = (413, f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB")
        response = JSONResponse({"detail": error[1]}, error[0]) if error else await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    @app.exception_handler(IngestError)
    async def bad_document(_: Request, error: IngestError):
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(LLMError)
    async def model_failure(_: Request, error: LLMError):
        return JSONResponse({"detail": str(error)}, 503)

    @app.exception_handler(NotFound)
    async def not_found(_: Request, error: NotFound):
        return JSONResponse({"detail": str(error)}, 404)

    @app.get("/health")
    def health() -> dict[str, Any]:
        documents = assistant.store.documents()
        return {
            "status": "ok",
            "version": __version__,
            "engine": assistant.llm.label,
            "documents": len(documents),
            "chunks": sum(document["chunks"] for document in documents),
        }

    @app.get("/documents")
    def documents() -> list[dict[str, Any]]:
        return assistant.store.documents()

    @app.post("/documents", status_code=201)
    def upload(file: UploadFile) -> dict[str, Any]:
        return assistant.add_document(file.filename or "", file.file.read(MAX_BYTES + 1))

    @app.post("/documents/samples", status_code=201)
    def samples() -> list[dict[str, Any]]:
        return assistant.add_samples()

    @app.delete("/documents/{name}", status_code=204)
    def delete_document(name: str) -> None:
        assistant.delete_document(name)

    @app.post("/search")
    def search(body: SearchRequest) -> list[dict[str, Any]]:
        return [
            {
                "chunk": hit.chunk.id,
                "document": hit.chunk.document,
                "section": hit.chunk.section,
                "text": hit.chunk.text,
                "score": round(hit.score, 4),
                "evidence": round(hit.evidence, 3),
            }
            for hit in assistant.search(body.question, body.k, body.method)
        ]

    @app.post("/ask")
    def ask(body: AskRequest) -> dict[str, Any]:
        return assistant.answer(body.question, body.conversation)

    @app.post("/agent")
    def agent(body: AskRequest) -> dict[str, Any]:
        return assistant.answer(body.question, body.conversation, use_tools=True)

    @app.get("/conversations")
    def conversations() -> list[dict[str, Any]]:
        return assistant.store.conversations()

    @app.get("/conversations/{identifier}")
    def conversation(identifier: str) -> list[dict[str, Any]]:
        if not assistant.store.has_conversation(identifier):
            raise NotFound("The conversation does not exist")
        return assistant.store.messages(identifier)

    @app.delete("/conversations/{identifier}", status_code=204)
    def delete_conversation(identifier: str) -> None:
        if not assistant.store.delete_conversation(identifier):
            raise NotFound("The conversation does not exist")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
