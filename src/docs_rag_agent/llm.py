"""Language models behind one interface: Ollama, and an offline replacement made with rules."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import httpx

from .retrieval import tokenize

REFUSAL = "I could not find this in the documents."


class LLMError(RuntimeError):
    """The model could not answer; the message is safe to show to the user."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any


@dataclass(frozen=True)
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    label: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply: ...


class OllamaClient:
    """Client of the local Ollama server. Temperature 0 and a fixed seed make runs comparable."""

    def __init__(self, url: str, model: str, timeout: float, transport: httpx.BaseTransport | None = None) -> None:
        self.model = model
        self.label = f"ollama:{model}"
        # trust_env=False: a proxy configured for the Internet must not receive local requests.
        self.http = httpx.Client(
            base_url=url, timeout=httpx.Timeout(timeout, connect=5), transport=transport, trust_env=False
        )

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "seed": 7, "num_ctx": 8192, "num_predict": 600},
        }
        if tools:
            body["tools"] = tools
        try:
            response = self.http.post("/api/chat", json=body)
        except httpx.ConnectError as error:
            raise LLMError("Ollama is not running. Start it, or use the offline mode") from error
        except httpx.TimeoutException as error:
            raise LLMError("The model took too long. Increase DRA_OLLAMA_TIMEOUT or use a smaller model") from error
        except httpx.HTTPError as error:
            raise LLMError("The connection with Ollama failed") from error
        if response.status_code == 404:
            raise LLMError(f"The model is not installed. Run: ollama pull {self.model}")
        if response.status_code != 200:
            raise LLMError(f"Ollama answered with the error {response.status_code}")
        try:
            message = response.json()["message"]
            calls = [
                ToolCall(call["function"]["name"], call["function"]["arguments"])
                for call in message.get("tool_calls") or []
            ]
            return Reply((message.get("content") or "").strip(), calls)
        except (ValueError, KeyError, TypeError) as error:
            raise LLMError("Ollama returned a response with an unexpected format") from error


class OfflineClient:
    """Replacement for demonstrations and tests. It is NOT a language model.

    It copies the sentences of the sources that share more words with the question, and it
    chooses tools with regular expressions. It does not understand or write text.
    """

    label = "offline rules (not a language model)"

    AREAS: ClassVar[dict[str, tuple[str, ...]]] = {
        "A": ("zone a", "distrito nacional"),
        "B": ("zone b", "santo domingo este", "santo domingo norte", "santo domingo oeste"),
        "C": ("zone c", "san cristobal", "san cristóbal", "boca chica", "los alcarrizos"),
    }

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply:
        results: list[str] = []
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            results.insert(0, message["content"])
        if results:
            return Reply(" ".join(self._describe(json.loads(result)) for result in results))
        prompt = next((m["content"] for m in reversed(messages) if "<question>" in m["content"]), None)
        if prompt is None:
            return Reply(REFUSAL)
        question = prompt.split("<question>")[1].split("</question>")[0].strip()
        call = self._choose_tool(question) if tools else None
        return Reply(tool_calls=[call]) if call else Reply(self._extract(question, prompt))

    def _choose_tool(self, question: str) -> ToolCall | None:
        text = question.lower()
        day = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
        if day and re.search(r"\b(days?|until|left|long)\b", text):
            return ToolCall("days_until", {"day": day.group()})
        percentage = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent) of (?:rd\$)?\s*(\d[\d,]*(?:\.\d+)?)", text)
        if percentage:
            return ToolCall("calculator", {"expression": f"{percentage[1]} / 100 * {percentage[2].replace(',', '')}"})
        arithmetic = re.search(r"[\d(][\d.\s()]*(?:[-+*/]\s*[\d(][\d.\s()]*)+", text)
        if arithmetic:
            return ToolCall("calculator", {"expression": arithmetic.group().strip()})
        appliance = next(
            (name for name in ("refrigerator", "washer", "air conditioner", "stove") if name in text), None
        )
        zone = next((zone for zone, names in self.AREAS.items() if any(name in text for name in names)), None)
        if appliance and zone and re.search(r"\b(cost|price|quote|pay|much|charge)\b", text):
            return ToolCall(
                "repair_quote",
                {
                    "appliance": appliance,
                    "zone": zone,
                    "emergency": "emergency" in text,
                    "over_65": bool(re.search(r"over 65|senior|older than 65", text)),
                    "service": "diagnosis" if re.search(r"diagnosis only|only the diagnosis", text) else "repair",
                },
            )
        return None

    @staticmethod
    def _describe(result: dict[str, Any]) -> str:
        if "error" in result:
            return f"The tool could not be used: {result['error']}."
        values = ", ".join(f"{key.replace('_', ' ')} = {value}" for key, value in result.items())
        return f"Result: {values.rstrip('.')}."

    @staticmethod
    def _extract(question: str, prompt: str) -> str:
        words = set(tokenize(question))
        candidates: list[tuple[int, int, int, str]] = []
        for number, text in re.findall(r'<source id="(\d+)"[^>]*>\n(.*?)\n</source>', prompt, re.S):
            for block in text.split("\n\n"):
                is_table = block.startswith("|")
                rows = block.split("\n") if is_table else re.split(r"(?<=[.!?:])\s+", block.replace("\n", " "))
                for row in rows:
                    if re.fullmatch(r"[\s|:-]*", row):
                        continue
                    clean = row.replace("**", "").strip(" |-").replace(" | ", ": ")
                    shared = len(words & set(tokenize(clean)))
                    if shared:
                        candidates.append((-shared, int(number), len(candidates), clean))
        if not candidates:
            return REFUSAL
        return " ".join(f"{text.rstrip('.')} [{number}]." for _, number, _, text in sorted(candidates)[:2])


def build_llm(kind: str, url: str, model: str, timeout: float) -> LLM:
    return OllamaClient(url, model, timeout) if kind == "ollama" else OfflineClient()
