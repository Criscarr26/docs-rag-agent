from __future__ import annotations

import io
from itertools import pairwise

import pytest
from fpdf import FPDF
from pypdf import PdfWriter

from docs_rag_agent import ingest
from docs_rag_agent.ingest import IngestError, chunk_document, read_sections, safe_name, split_text


def make_pdf(*pages: str) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def test_markdown_is_divided_by_headings():
    sections = read_sections("a.md", b"Before\n# One\nfirst\n## Two ##\nsecond\n# Empty\n")
    assert [(s.title, s.text) for s in sections] == [("Introduction", "Before"), ("One", "first"), ("Two", "second")]


def test_a_comment_inside_a_code_block_is_not_a_heading():
    sections = read_sections("a.md", b"# Install\n```\n# this is a comment\nrun\n```\nend")
    assert len(sections) == 1
    assert "# this is a comment" in sections[0].text


def test_pdf_has_one_section_for_each_page_with_text():
    sections = read_sections("a.pdf", make_pdf("First page", "", "Third page"))
    assert [(s.title, s.text) for s in sections] == [("Page 1", "First page"), ("Page 3", "Third page")]


def test_text_files_accept_utf8_with_bom_and_windows_encoding():
    assert read_sections("a.txt", "\ufeffseñal".encode())[0].text == "señal"
    assert read_sections("a.txt", "señal".encode("cp1252"))[0].text == "señal"


def test_protected_pdf_is_explained():
    writer = PdfWriter(clone_from=io.BytesIO(make_pdf("secret")))
    writer.encrypt("password", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(IngestError, match="password"):
        read_sections("a.pdf", buffer.getvalue())


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.md", b"  \n ", "empty"),
        ("a.md", b"# Only a heading", "no text"),
        ("a.txt", b"MZ\x00\x01\x02", "not text"),
        ("a.pdf", b"this is not a pdf", "damaged"),
        ("a.pdf", b"%PDF-1.7\ntruncated", "damaged"),
        ("a.pdf", make_pdf(""), "no text"),
    ],
)
def test_unusable_files_are_explained(name, data, message):
    with pytest.raises(IngestError, match=message):
        read_sections(name, data)


def test_large_files_are_rejected(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_BYTES", 10)
    with pytest.raises(IngestError, match="larger"):
        read_sections("a.txt", b"x" * 11)


@pytest.mark.parametrize("name", ["../../etc/policy.md", r"C:\temp\policy.md", "policy.md"])
def test_names_lose_their_folder(name):
    assert safe_name(name) == "policy.md"


@pytest.mark.parametrize("name", ["", "..", "a.exe", "a", ".md/", "x" * 130 + ".md"])
def test_invalid_names_are_rejected(name):
    with pytest.raises(IngestError):
        safe_name(name)


def test_chunks_respect_the_size_and_keep_every_word():
    text = "\n\n".join(f"Paragraph {n} " + "word " * (n % 7 * 10) + f"end{n}." for n in range(60))
    chunks = split_text(text, size=400, overlap=80)
    assert max(map(len, chunks)) <= 400
    assert set(text.split()) == {word for chunk in chunks for word in chunk.split()}


def test_consecutive_chunks_share_their_border():
    text = "\n\n".join(f"Sentence number {n} of the document." for n in range(20))
    chunks = split_text(text, size=200, overlap=80)
    assert len(chunks) > 3
    for previous, following in pairwise(chunks):
        assert previous.split("\n\n")[-2:] == following.split("\n\n")[:2]


def test_a_text_without_spaces_is_also_divided():
    assert [len(chunk) for chunk in split_text("x" * 1000, size=300, overlap=50)] == [300, 300, 300, 100]


def test_identifiers_are_stable_and_unique():
    data = ("# A\n" + "Text of the section. " * 100 + "\n# A\nrepeated title").encode()
    first, second = chunk_document("a.md", data), chunk_document("a.md", data)
    assert first == second
    assert len({chunk.id for chunk in first}) == len(first) > 2
