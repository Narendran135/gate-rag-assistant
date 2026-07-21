"""PDF loading: one record per page, carrying source filename and page number."""

from pathlib import Path

from pypdf import PdfReader


def load_pdf(pdf_path):
    """Read a PDF into a list of {text, source, page} dicts, one per non-empty page."""
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        pages.append({"text": text, "source": path.name, "page": page_number})
    return pages


def find_pdfs(documents_dir):
    """Return every .pdf under documents_dir, sorted for deterministic ingestion order."""
    return sorted(Path(documents_dir).glob("*.pdf"))
