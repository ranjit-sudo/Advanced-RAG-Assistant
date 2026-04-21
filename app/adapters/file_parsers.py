from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


def parse_file(file_path: Path) -> list[tuple[int, str]]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(file_path)
    if suffix == ".docx":
        return _parse_docx(file_path)
    if suffix == ".txt":
        return _parse_txt(file_path)
    if suffix == ".csv":
        return _parse_csv(file_path)
    raise ValueError(f"Unsupported file format: {suffix}")


def _parse_pdf(file_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(file_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        pages.append((idx, page.extract_text() or ""))
    return pages


def _parse_docx(file_path: Path) -> list[tuple[int, str]]:
    doc = DocxDocument(str(file_path))
    text = "\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())
    return [(1, text)]


def _parse_txt(file_path: Path) -> list[tuple[int, str]]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return [(1, text)]


def _parse_csv(file_path: Path) -> list[tuple[int, str]]:
    content = file_path.read_text(encoding="utf-8", errors="ignore")
    csv_reader = csv.reader(StringIO(content))
    rows = [" | ".join(row) for row in csv_reader]
    return [(1, "\n".join(rows))]
