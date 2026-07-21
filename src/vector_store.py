"""ChromaDB wrapper: one persistent collection holding every document chunk."""

import chromadb

import config


def chunk_id(chunk):
    """Stable id for a chunk, so re-ingesting the same file overwrites instead of duplicating."""
    return f"{chunk['source']}::{chunk['chunk_index']}"


class VectorStore:
    def __init__(self, persist_dir=None, collection_name=None):
        self._client = chromadb.PersistentClient(path=str(persist_dir or config.VECTORSTORE_DIR))
        self._collection = self._client.get_or_create_collection(
            name=collection_name or config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks, embeddings):
        """Upsert chunks with their vectors, keyed by source + chunk_index."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        self._collection.upsert(
            ids=[chunk_id(chunk) for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                }
                for chunk in chunks
            ],
        )

    def query(self, embedding, k):
        """Return the k nearest chunks as {text, source, page, chunk_index, distance} dicts."""
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        matches = []
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            matches.append(
                {
                    "text": text,
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "chunk_index": metadata["chunk_index"],
                    "distance": distance,
                }
            )
        return matches

    def count(self):
        return self._collection.count()

    def ids_for_source(self, source):
        """Every stored chunk id belonging to one source file."""
        result = self._collection.get(where={"source": source}, include=[])
        return result["ids"]

    def delete_ids(self, ids):
        if ids:
            self._collection.delete(ids=ids)
