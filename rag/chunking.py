"""Text extraction (multi-format) and chunking utilities."""
import csv
import os

import pdfplumber
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation

# Extensions this app knows how to extract text from
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".txt", ".md", ".csv", ".xlsx",
}


def extract_text(file_path: str) -> list[dict]:
    """Dispatch to the right extractor based on file extension.

    Returns a list of {"page": int, "text": str} dicts. "page" means an
    actual page for PDFs, a slide number for PPTX, a sheet number for
    XLSX, and just 1 for formats without natural pagination (docx/txt/csv).
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    if ext == ".docx":
        return extract_text_from_docx(file_path)
    if ext == ".pptx":
        return extract_text_from_pptx(file_path)
    if ext in (".txt", ".md"):
        return extract_text_from_txt(file_path)
    if ext == ".csv":
        return extract_text_from_csv(file_path)
    if ext == ".xlsx":
        return extract_text_from_xlsx(file_path)
    raise ValueError(f"Unsupported file type: {ext}")


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text from a PDF, page by page.

    Returns a list of {"page": int, "text": str} dicts, skipping blank pages.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                pages.append({"page": i, "text": text.strip()})
    return pages


def extract_text_from_docx(docx_path: str) -> list[dict]:
    """Extract text from a Word document.

    Word files don't have a fixed page concept (pagination depends on the
    viewer), so this returns the whole document as one "page". Paragraphs
    and table cell text are both included.
    """
    doc = Document(docx_path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip(" |"):
                parts.append(row_text)

    text = "\n".join(parts).strip()
    return [{"page": 1, "text": text}] if text else []


def extract_text_from_pptx(pptx_path: str) -> list[dict]:
    """Extract text from a PowerPoint file, one entry per slide."""
    prs = Presentation(pptx_path)
    slides = []
    for i, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text.strip())
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip(" |"):
                        parts.append(row_text)
        text = "\n".join(parts).strip()
        if text:
            slides.append({"page": i, "text": text})
    return slides


def extract_text_from_txt(txt_path: str) -> list[dict]:
    """Read a plain text or markdown file as-is (whole file = one page)."""
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    return [{"page": 1, "text": text}] if text else []


def extract_text_from_csv(csv_path: str) -> list[dict]:
    """Read a CSV, rendering each row as 'col: value' pairs joined together."""
    rows_text = []
    with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if header:
                pairs = [f"{h}: {v}" for h, v in zip(header, row)]
                rows_text.append(", ".join(pairs))
            else:
                rows_text.append(", ".join(row))
    text = "\n".join(rows_text).strip()
    return [{"page": 1, "text": text}] if text else []


def extract_text_from_xlsx(xlsx_path: str) -> list[dict]:
    """Read an Excel workbook, one entry per sheet."""
    wb = load_workbook(xlsx_path, data_only=True)
    sheets = []
    for i, sheet_name in enumerate(wb.sheetnames, start=1):
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header, *data_rows = rows
        lines = [f"Sheet: {sheet_name}"]
        for row in data_rows:
            if row is None or not any(cell not in (None, "") for cell in row):
                continue
            if header:
                pairs = [
                    f"{h}: {v}" for h, v in zip(header, row) if v not in (None, "")
                ]
                lines.append(", ".join(pairs))
            else:
                lines.append(", ".join(str(v) for v in row if v not in (None, "")))
        text = "\n".join(lines).strip()
        if text:
            sheets.append({"page": i, "text": text})
    return sheets


def chunk_text(
    pages: list[dict],
    source: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict]:
    """Split page-level text into overlapping chunks.

    Chunking is done per-page (simpler, and keeps page metadata accurate).
    Each chunk carries metadata: source filename + page number, which lets
    you cite where an answer came from.

    Returns a list of {"id": str, "text": str, "metadata": dict} dicts.
    """
    chunks = []
    chunk_idx = 0

    for page in pages:
        text = page["text"]
        page_num = page["page"]
        start = 0
        n = len(text)

        if n <= chunk_size:
            chunks.append(_make_chunk(source, page_num, chunk_idx, text))
            chunk_idx += 1
            continue

        while start < n:
            end = min(start + chunk_size, n)
            piece = text[start:end]
            chunks.append(_make_chunk(source, page_num, chunk_idx, piece))
            chunk_idx += 1
            if end == n:
                break
            start = end - chunk_overlap  # overlap keeps context across chunk boundaries

    return chunks


def _make_chunk(source: str, page_num: int, chunk_idx: int, text: str) -> dict:
    return {
        "id": f"{source}::p{page_num}::c{chunk_idx}",
        "text": text,
        "metadata": {"source": source, "page": page_num},
    }
