"""Read documents and divide them into chunks that keep their section."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED = (".md", ".txt", ".pdf")
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 500
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


class IngestError(ValueError):
    """The document cannot be used; the message is safe to show to the user."""


@dataclass(frozen=True)
class Section:
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str
    section: str
    text: str

    @property
    def searchable(self) -> str:
        """Text used for retrieval: the document and section names give context to the chunk."""
        name = re.sub(r"[-_]+", " ", self.document.rsplit(".", 1)[0])
        return f"{name}. {self.section}.\n{self.text}"


def safe_name(name: str) -> str:
    """Return a plain file name, without folders or control characters."""
    base = re.split(r"[\\/]", name)[-1].strip()
    base = re.sub(r"[^\w .()-]", "_", unicodedata.normalize("NFC", base))
    if not base.strip(" ._") or len(base) > 120:
        raise IngestError("The file name is not valid")
    if not base.lower().endswith(SUPPORTED):
        raise IngestError(f"Only these formats are supported: {', '.join(SUPPORTED)}")
    return base


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = "".join(char for char in text if char in "\n\t" or unicodedata.category(char)[0] != "C")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.strip() for line in text.split("\n"))).strip()


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _markdown_sections(text: str) -> list[Section]:
    """Divide by headings. Blocks of code are not read as headings."""
    sections: list[Section] = []
    title, lines, in_code = "Introduction", [], False

    def close() -> None:
        body = clean_text("\n".join(lines))
        if body:
            sections.append(Section(title, body))

    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line)
        if heading:
            close()
            title, lines = heading.group(2), []
        else:
            lines.append(line)
    close()
    return sections


def _pdf_sections(data: bytes) -> list[Section]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError("The PDF is protected with a password")
        if len(reader.pages) > MAX_PAGES:
            raise IngestError(f"The PDF has more than {MAX_PAGES} pages")
        pages = [clean_text(page.extract_text() or "") for page in reader.pages]
    except IngestError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, OSError, RecursionError) as error:
        raise IngestError("The PDF is damaged or is not a PDF") from error
    sections = [Section(f"Page {number}", text) for number, text in enumerate(pages, 1) if text]
    if not sections:
        raise IngestError("The PDF has no text. It may be a scan, and this project does not include OCR")
    return sections


def read_sections(name: str, data: bytes) -> list[Section]:
    if not data.strip():
        raise IngestError("The file is empty")
    if len(data) > MAX_BYTES:
        raise IngestError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB")
    extension = name.lower().rsplit(".", 1)[-1]
    if extension == "pdf":
        return _pdf_sections(data)
    if b"\x00" in data[:4096]:
        raise IngestError("The file is not text")
    text = _decode(data)
    sections = _markdown_sections(text) if extension == "md" else [Section("Text", clean_text(text))]
    sections = [section for section in sections if section.text]
    if not sections:
        raise IngestError("The file has no text")
    return sections


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[\"'(A-ZÁÉÍÓÚÑ¿¡0-9])", text) if part.strip()]


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Group paragraphs, lists and tables up to `size` characters.

    Consecutive chunks share their last units, up to `overlap` characters, so that an idea
    that crosses the limit is complete in one of them.
    """
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if len(block) <= size:
            units.append(block)
            continue
        is_list = re.match(r"^(\||[-*] |\d+\. )", block)
        for part in block.split("\n") if is_list else split_sentences(block.replace("\n", " ")):
            units.extend(part[start : start + size] for start in range(0, len(part), size))

    chunks: list[str] = []
    current: list[str] = []
    for unit in filter(None, units):
        if current and len("\n\n".join([*current, unit])) > size:
            chunks.append("\n\n".join(current))
            shared: list[str] = []
            while current and len("\n\n".join([current[-1], *shared])) <= overlap:
                shared.insert(0, current.pop())
            fits = len("\n\n".join([*shared, unit])) <= size
            current = shared if fits else []
        current.append(unit)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(name: str, data: bytes) -> list[Chunk]:
    chunks = []
    for position, section in enumerate(read_sections(name, data), 1):
        for part, text in enumerate(split_text(section.text), 1):
            chunks.append(Chunk(f"{name}#{position}.{part}", name, section.title, text))
    return chunks
