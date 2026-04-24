from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader
from pptx import Presentation


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".json",
    ".docx",
    ".doc",
    ".xlsx",
    ".xls",
    ".pptx",
    ".html",
    ".htm",
    ".xml",
}


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[Page {page_number}]\n{text}")
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    tables = []
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            tables.append("\n".join(rows))
    return "\n\n".join(paragraphs + tables)


def _read_doc(path: Path) -> str:
    try:
        import textract  # type: ignore

        return textract.process(str(path)).decode("utf-8", errors="ignore")
    except Exception as exc:  # pragma: no cover
        raise ValueError(
            "Legacy .doc support requires the optional textract dependency and matching system tooling."
        ) from exc


def _read_tabular(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        frame = pd.read_csv(path, sep=sep)
        return frame.to_csv(index=False)

    sheets = pd.read_excel(path, sheet_name=None)
    sections = []
    for sheet_name, frame in sheets.items():
        sections.append(f"[Sheet: {sheet_name}]\n{frame.fillna('').to_csv(index=False)}")
    return "\n\n".join(sections)


def _read_pptx(path: Path) -> str:
    presentation = Presentation(str(path))
    slides = []
    for slide_number, slide in enumerate(presentation.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and str(shape.text).strip():
                parts.append(str(shape.text).strip())
        if parts:
            slides.append(f"[Slide {slide_number}]\n" + "\n".join(parts))
    return "\n\n".join(slides)


def _read_json(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    return json.dumps(payload, indent=2, ensure_ascii=True)


def load_text_from_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    if suffix == ".doc":
        return _read_doc(path)
    if suffix == ".pptx":
        return _read_pptx(path)
    if suffix in {".xlsx", ".xls", ".csv", ".tsv"}:
        return _read_tabular(path)
    if suffix == ".json":
        return _read_json(path)
    return path.read_text(encoding="utf-8", errors="ignore")
