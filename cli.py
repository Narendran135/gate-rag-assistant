"""Command line entry point: `python cli.py ingest` and `python cli.py ask "<question>"`."""

import argparse

from rich.console import Console

import config
from src.ingest import ingest_documents
from src.query import answer_question

console = Console()


def run_ingest(args):
    ingest_documents(documents_dir=args.documents_dir)


def print_sources(sources):
    console.print("\n[bold]Sources[/bold]")
    for number, source in enumerate(sources, start=1):
        console.print(
            f"  [{number}] {source['source']} - page {source['page']}, chunk {source['chunk_index']}"
        )
        console.print(f"      [dim]{source['snippet']}[/dim]")


def run_ask(args):
    result = answer_question(args.question, k=args.top_k)
    console.print("\n[bold]Answer[/bold]")
    console.print(result["answer"])
    if result["sources"]:
        print_sources(result["sources"])


def build_parser():
    parser = argparse.ArgumentParser(description="GATE RAG Study Assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="ingest PDFs into the vector store")
    ingest_parser.add_argument(
        "--documents-dir",
        default=config.DOCUMENTS_DIR,
        help=f"folder of PDFs to ingest (default: {config.DOCUMENTS_DIR})",
    )
    ingest_parser.set_defaults(func=run_ingest)

    ask_parser = subparsers.add_parser("ask", help="ask a question about the ingested documents")
    ask_parser.add_argument("question", help="the question to answer")
    ask_parser.add_argument(
        "--top-k", type=int, default=config.TOP_K, help=f"passages to retrieve (default: {config.TOP_K})"
    )
    ask_parser.set_defaults(func=run_ask)

    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
