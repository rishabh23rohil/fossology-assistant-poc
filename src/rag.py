"""RAG query pipeline: retrieve, rerank, generate with source citations.

Uses ChromaDB for retrieval and Ollama for local LLM generation.
Every answer includes source citations pointing to the exact wiki page
or source file.
"""

import ollama

from src.config import OLLAMA_MODEL, TOP_K_RETRIEVE, TOP_K_RERANK
from src.vectorstore import search


SYSTEM_PROMPT = """You are the FOSSology Assistant, an AI helper for the FOSSology \
open-source license compliance toolkit. Answer questions using ONLY the provided \
context. If the context does not contain enough information, say so explicitly.

Rules:
- Cite sources using [Source N] markers in your answer
- Be concise and technical
- If you don't know, say "I don't have enough information to answer this"
- Never make up file paths, issue numbers, or wiki pages
"""

QUERY_TEMPLATE = """Context (retrieved from FOSSology knowledge base):
{context}

Question: {query}

Provide a concise answer with [Source N] citations for every claim."""


def _format_context(results: list[dict]) -> tuple[str, list[dict]]:
    """Format retrieved chunks into numbered context with source list."""
    context_parts = []
    sources = []
    for i, r in enumerate(results, 1):
        context_parts.append(f"[Source {i}] {r['text']}")
        sources.append({
            "index": i,
            "metadata": r["metadata"],
            "relevance": 1 - r.get("distance", 0),  # cosine distance to similarity
        })
    return "\n\n---\n\n".join(context_parts), sources


def _rerank_by_distance(results: list[dict], top_k: int) -> list[dict]:
    """Simple reranking: sort by distance (ascending) and take top_k.

    In the full implementation, this would use a cross-encoder model
    like cross-encoder/ms-marco-MiniLM-L-6-v2 for better precision.
    For the PoC, we rely on ChromaDB's cosine similarity ranking.
    """
    sorted_results = sorted(results, key=lambda x: x.get("distance", 1.0))
    return sorted_results[:top_k]


def query(question: str, source_type: str = None) -> dict:
    """Run the full RAG pipeline: retrieve -> rerank -> generate.

    Args:
        question: Natural language question about FOSSology
        source_type: Optional filter ('wiki', 'code_comment')

    Returns:
        Dict with 'answer', 'sources', and 'model' keys.
    """
    # 1. Retrieve
    results = search(question, top_k=TOP_K_RETRIEVE, source_type=source_type)

    if not results:
        return {
            "answer": "No relevant information found in the knowledge base.",
            "sources": [],
            "model": OLLAMA_MODEL,
        }

    # 2. Rerank (simplified for PoC; full version uses cross-encoder)
    reranked = _rerank_by_distance(results, TOP_K_RERANK)

    # 3. Format context with citations
    context, sources = _format_context(reranked)

    # 4. Generate answer via Ollama
    prompt = QUERY_TEMPLATE.format(context=context, query=question)

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        answer = response["message"]["content"]
    except Exception as e:
        answer = (
            f"LLM generation failed ({e}). "
            "Showing top retrieved sources instead:\n\n"
            + "\n".join(
                f"- [{s['metadata'].get('source_type', '?')}] "
                f"{s['metadata'].get('url', 'N/A')}"
                for s in sources
            )
        )

    return {
        "answer": answer,
        "sources": sources,
        "model": OLLAMA_MODEL,
    }


def search_only(question: str, top_k: int = 5, source_type: str = None) -> list[dict]:
    """Raw vector search without LLM generation (useful for debugging)."""
    results = search(question, top_k=top_k, source_type=source_type)
    return [
        {
            "text": r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"],
            "metadata": r["metadata"],
            "similarity": round(1 - r.get("distance", 0), 4),
        }
        for r in results
    ]
