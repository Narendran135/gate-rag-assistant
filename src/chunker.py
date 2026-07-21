"""Fixed-size overlapping text splitter that preserves page-level provenance."""


def split_text(text, chunk_size, chunk_overlap):
    """Split text into overlapping windows, cutting at whitespace when possible."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def chunk_pages(pages, chunk_size, chunk_overlap):
    """Turn page records into chunk dicts with source, page and a per-document chunk_index."""
    chunks = []
    chunk_index = 0
    for page in pages:
        for chunk_text in split_text(page["text"], chunk_size, chunk_overlap):
            chunks.append(
                {
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": chunk_index,
                }
            )
            chunk_index += 1
    return chunks
