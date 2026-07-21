"""Embedding client backed by a local Ollama server."""

from ollama import Client

import config

_client = Client(host=config.OLLAMA_HOST)


def embed_texts(texts, model=None):
    """Embed a list of strings, returning one vector per input in the same order."""
    if not texts:
        return []
    response = _client.embed(model=model or config.EMBEDDING_MODEL, input=texts)
    return [list(vector) for vector in response["embeddings"]]


def embed_text(text, model=None):
    """Embed a single string and return its vector."""
    return embed_texts([text], model=model)[0]
