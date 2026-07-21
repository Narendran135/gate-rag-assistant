"""Ingestion service: load -> chunk -> embed -> store, over a folder of PDFs."""

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

import config
from src.chunker import chunk_pages
from src.embeddings import embed_texts
from src.loaders import find_pdfs, load_pdf
from src.vector_store import VectorStore

console = Console()


def ingest_pdf(pdf_path, store):
    """Ingest one PDF, replacing any chunks previously stored for that filename."""
    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not chunks:
        return 0
    store.delete_ids(store.ids_for_source(pdf_path.name))
    store.add(chunks, embed_texts([chunk["text"] for chunk in chunks]))
    return len(chunks)


def ingest_documents(documents_dir=None, store=None):
    """Ingest every PDF in documents_dir. Re-running over the same files does not duplicate."""
    documents_dir = documents_dir or config.DOCUMENTS_DIR
    store = store or VectorStore()
    pdfs = find_pdfs(documents_dir)

    if not pdfs:
        console.print(f"[yellow]No PDFs found in {documents_dir}[/yellow]")
        return {"files": 0, "chunks": 0, "total_chunks": store.count()}

    ingested_chunks = 0
    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} files"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Ingesting", total=len(pdfs))
        for pdf in pdfs:
            progress.update(task, description=f"Ingesting {pdf.name}")
            ingested_chunks += ingest_pdf(pdf, store)
            progress.advance(task)

    summary = {"files": len(pdfs), "chunks": ingested_chunks, "total_chunks": store.count()}
    console.print(
        f"[green]Ingested {summary['chunks']} chunks from {summary['files']} file(s). "
        f"Collection now holds {summary['total_chunks']} chunks.[/green]"
    )
    return summary
