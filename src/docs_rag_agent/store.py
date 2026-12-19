"""SQLite storage for documents, chunks and conversations."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .ingest import Chunk, IngestError

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    name TEXT PRIMARY KEY COLLATE NOCASE, sha256 TEXT NOT NULL UNIQUE, bytes INTEGER NOT NULL, added_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, document TEXT NOT NULL COLLATE NOCASE REFERENCES documents(name) ON DELETE CASCADE,
    position INTEGER NOT NULL, section TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, conversation TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, details TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation, id);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One connection for each operation: the API uses several threads."""
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def save_document(self, name: str, data: bytes, chunks: list[Chunk]) -> bool:
        """Save or replace a document. Return True when it replaced another one."""
        digest = hashlib.sha256(data).hexdigest()
        with self._connect() as db:
            same = db.execute("SELECT name FROM documents WHERE sha256 = ?", (digest,)).fetchone()
            if same and same["name"].lower() != name.lower():
                raise IngestError(f"The same content is already indexed as {same['name']}")
            replaced = db.execute("DELETE FROM documents WHERE name = ?", (name,)).rowcount > 0
            db.execute("INSERT INTO documents VALUES (?, ?, ?, ?)", (name, digest, len(data), _now()))
            rows = [(c.id, name, position, c.section, c.text) for position, c in enumerate(chunks)]
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)", rows)
        return replaced

    def delete_document(self, name: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM documents WHERE name = ?", (name,)).rowcount > 0

    def documents(self) -> list[dict[str, Any]]:
        query = """SELECT d.name, d.bytes, d.added_at, COUNT(c.id) AS chunks FROM documents d
                   LEFT JOIN chunks c ON c.document = d.name GROUP BY d.name ORDER BY d.name"""
        with self._connect() as db:
            return [dict(row) for row in db.execute(query)]

    def chunks(self) -> list[Chunk]:
        with self._connect() as db:
            rows = db.execute("SELECT id, document, section, text FROM chunks ORDER BY document, position")
            return [Chunk(row["id"], row["document"], row["section"], row["text"]) for row in rows]

    def signature(self) -> tuple[tuple[str, str], ...]:
        """It changes when the documents change, also when another process changes them."""
        with self._connect() as db:
            rows = db.execute("SELECT name, sha256 FROM documents ORDER BY name")
            return tuple((row["name"], row["sha256"]) for row in rows)

    def create_conversation(self, title: str) -> str:
        identifier = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO conversations VALUES (?, ?, ?)", (identifier, title[:80], _now()))
        return identifier

    def has_conversation(self, identifier: str) -> bool:
        with self._connect() as db:
            return db.execute("SELECT 1 FROM conversations WHERE id = ?", (identifier,)).fetchone() is not None

    def add_exchange(self, conversation: str, question: str, answer: str, details: dict[str, Any]) -> None:
        """Save the question and the answer together, so that a failure never leaves half of them."""
        rows = [
            (conversation, "user", question, None, _now()),
            (conversation, "assistant", answer, json.dumps(details, ensure_ascii=False), _now()),
        ]
        with self._connect() as db:
            db.executemany(
                "INSERT INTO messages (conversation, role, content, details, created_at) VALUES (?, ?, ?, ?, ?)", rows
            )

    def messages(self, conversation: str) -> list[dict[str, Any]]:
        query = "SELECT role, content, details, created_at FROM messages WHERE conversation = ? ORDER BY id"
        with self._connect() as db:
            rows = [dict(row) for row in db.execute(query, (conversation,))]
        return [{**row, "details": json.loads(row["details"]) if row["details"] else None} for row in rows]

    def conversations(self) -> list[dict[str, Any]]:
        query = "SELECT id, title, created_at FROM conversations ORDER BY created_at DESC, rowid DESC LIMIT 100"
        with self._connect() as db:
            return [dict(row) for row in db.execute(query)]

    def delete_conversation(self, identifier: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM conversations WHERE id = ?", (identifier,)).rowcount > 0
