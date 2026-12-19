"""Settings, read from environment variables that start with DRA_."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    database: Path = ROOT / "data" / "assistant.sqlite3"
    sample_documents: Path = ROOT / "data" / "company"
    fees: Path = ROOT / "data" / "fees.json"
    llm: str = "offline"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"
    ollama_timeout: float = 180.0
    top_k: int = 4
    min_evidence: float = 0.15
    max_steps: int = 4

    def __post_init__(self) -> None:
        if self.llm not in {"offline", "ollama"}:
            raise ValueError(f"DRA_LLM must be 'offline' or 'ollama', not {self.llm!r}")
        if not 1 <= self.top_k <= 20:
            raise ValueError("DRA_TOP_K must be between 1 and 20")
        if not 0 <= self.min_evidence <= 1:
            raise ValueError("DRA_MIN_EVIDENCE must be between 0 and 1")
        if not 1 <= self.max_steps <= 10:
            raise ValueError("DRA_MAX_STEPS must be between 1 and 10")

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        readers = {
            "database": ("DRA_DATABASE", Path),
            "llm": ("DRA_LLM", str),
            "ollama_url": ("DRA_OLLAMA_URL", str),
            "ollama_model": ("DRA_OLLAMA_MODEL", str),
            "ollama_timeout": ("DRA_OLLAMA_TIMEOUT", float),
            "top_k": ("DRA_TOP_K", int),
            "min_evidence": ("DRA_MIN_EVIDENCE", float),
            "max_steps": ("DRA_MAX_STEPS", int),
        }
        values = {}
        for field, (variable, convert) in readers.items():
            raw = os.environ.get(variable)
            if raw:
                try:
                    values[field] = convert(raw)
                except ValueError as error:
                    raise ValueError(f"{variable} has an invalid value: {raw!r}") from error
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)
