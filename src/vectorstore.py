"""Embedding and ChromaDB vector store management.

Embeds chunks using sentence-transformers/all-MiniLM-L6-v2 and
stores them in a persistent ChromaDB collection.
"""

import hashlib
import os

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION, EMBEDDING_MODEL


_model: SentenceTransformer = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load the sentence-transformers model."""
    global _model
    if _model is None:
        print(f"  [embed] Loading {EMBEDDING_MODEL} ...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_chroma_client() -> chromadb.ClientAPI:
    """Get a persistent ChromaDB client."""
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def get_or_create_collection(client: chromadb.ClientAPI) -> chromadb.Collection:
    """Get or create the FOSSology knowledge collection."""
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_id(chunk: dict) -> str:
    """Generate a deterministic ID for a chunk."""
    content = chunk["text"] + str(chunk.get("metadata", {}))
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def index_chunks(chunks: list[dict]) -> int:
    """Embed and store chunks in ChromaDB. Returns count of indexed chunks."""
    if not chunks:
        return 0

    model = get_embedding_model()
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    # Batch processing
    batch_size = 100
    total_indexed = 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        metadatas = [c["metadata"] for c in batch]
        ids = [chunk_id(c) for c in batch]

        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        total_indexed += len(batch)
        print(f"  [embed] Indexed {total_indexed}/{len(chunks)} chunks", end="\r")

    print(f"  [embed] Done: {total_indexed} chunks indexed in ChromaDB")
    return total_indexed


def search(query: str, top_k: int = 10, source_type: str = None) -> list[dict]:
    """Search the vector store for relevant chunks.

    Args:
        query: Natural language query
        top_k: Number of results to return
        source_type: Optional filter (e.g., 'wiki', 'code_comment')

    Returns:
        List of dicts with 'text', 'metadata', and 'distance' keys.
    """
    model = get_embedding_model()
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    query_embedding = model.encode([query]).tolist()

    where_filter = None
    if source_type:
        where_filter = {"source_type": source_type}

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    items = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        items.append({"text": doc, "metadata": meta, "distance": dist})

    return items


def collection_stats() -> dict:
    """Return basic stats about the indexed collection."""
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    count = collection.count()
    return {"collection": CHROMA_COLLECTION, "total_chunks": count}
