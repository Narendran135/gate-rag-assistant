"""Query service: embed question -> retrieve top-k -> grounded prompt -> answer + citations."""

import config
from src.embeddings import embed_text
from src.llm import generate
from src.vector_store import VectorStore

SYSTEM_PROMPT = (
    "You are a GATE exam study assistant. Answer ONLY from the numbered context passages "
    "given by the user. Never use outside knowledge and never guess. If the passages do not "
    "contain the answer, reply exactly: I don't know based on the provided documents. "
    "Cite the passages you used inline as [1], [2], and so on."
)

NO_CONTEXT_ANSWER = "I don't know based on the provided documents. Nothing has been ingested yet."

SNIPPET_LENGTH = 240


def format_context(matches):
    """Render retrieved chunks as numbered, attributed passages for the prompt."""
    blocks = []
    for number, match in enumerate(matches, start=1):
        blocks.append(
            f"[{number}] (source: {match['source']}, page {match['page']}, "
            f"chunk {match['chunk_index']})\n{match['text']}"
        )
    return "\n\n".join(blocks)


def build_prompt(question, matches):
    return (
        f"Context passages:\n\n{format_context(matches)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the passages above, citing them as [n]."
    )


def to_sources(matches):
    return [
        {
            "source": match["source"],
            "page": match["page"],
            "chunk_index": match["chunk_index"],
            "snippet": match["text"][:SNIPPET_LENGTH].replace("\n", " ").strip(),
        }
        for match in matches
    ]


def answer_question(question, k=None, store=None):
    """Answer a question from the vector store, returning {answer, sources}."""
    store = store or VectorStore()
    matches = store.query(embed_text(question), k=k or config.TOP_K)
    if not matches:
        return {"answer": NO_CONTEXT_ANSWER, "sources": []}
    answer = generate(SYSTEM_PROMPT, build_prompt(question, matches))
    return {"answer": answer, "sources": to_sources(matches)}
