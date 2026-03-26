"""CLI interface for the FOSSology Assistant PoC.

Usage:
    python -m src.cli ingest          # Ingest wiki + code into vector store
    python -m src.cli ask "question"  # Ask a question (RAG pipeline)
    python -m src.cli search "query"  # Raw vector search (no LLM)
    python -m src.cli stats           # Show collection stats
"""

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    name="fossology-assistant",
    help="FOSSology AI Assistant PoC — RAG-based Q&A with Nirjas code analysis",
)
console = Console()


@app.command()
def ingest(
    fossology_dir: str = typer.Option(
        None, "--repo", "-r", help="Path to local FOSSology clone (optional; will clone if not provided)"
    ),
    skip_code: bool = typer.Option(False, "--skip-code", help="Skip code ingestion (wiki only)"),
):
    """Ingest FOSSology wiki and source code into the vector store."""
    from src.ingest_wiki import ingest_wiki
    from src.ingest_code import ingest_code
    from src.vectorstore import index_chunks

    all_chunks = []

    console.print("\n[bold blue]Step 1:[/] Ingesting wiki pages...\n")
    wiki_chunks = ingest_wiki()
    all_chunks.extend(wiki_chunks)

    if not skip_code:
        console.print("\n[bold blue]Step 2:[/] Extracting code comments with Nirjas...\n")
        code_chunks = ingest_code(fossology_dir)
        all_chunks.extend(code_chunks)
    else:
        console.print("\n[dim]Skipping code ingestion (--skip-code)[/dim]\n")

    console.print(f"\n[bold blue]Step 3:[/] Embedding {len(all_chunks)} chunks into ChromaDB...\n")
    indexed = index_chunks(all_chunks)

    console.print(
        Panel(
            f"[green]Ingestion complete![/green]\n"
            f"Wiki chunks: {len(wiki_chunks)}\n"
            f"Code chunks: {len(all_chunks) - len(wiki_chunks)}\n"
            f"Total indexed: {indexed}",
            title="Summary",
        )
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask about FOSSology"),
    source: str = typer.Option(None, "--source", "-s", help="Filter by source type: wiki, code_comment"),
):
    """Ask a question about FOSSology using RAG (retrieval + LLM generation)."""
    from src.rag import query

    console.print(f"\n[bold]Question:[/] {question}\n")

    with console.status("Retrieving and generating answer..."):
        result = query(question, source_type=source)

    console.print(Panel(result["answer"], title=f"Answer (model: {result['model']})"))

    if result["sources"]:
        table = Table(title="Sources")
        table.add_column("#", style="cyan", width=4)
        table.add_column("Type", style="green", width=14)
        table.add_column("Location", style="blue")
        table.add_column("Relevance", style="yellow", width=10)

        for s in result["sources"]:
            meta = s["metadata"]
            location = meta.get("url", meta.get("page", meta.get("file_path", "N/A")))
            table.add_row(
                str(s["index"]),
                meta.get("source_type", "?"),
                location,
                f"{s['relevance']:.2%}",
            )

        console.print(table)


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results"),
    source: str = typer.Option(None, "--source", "-s", help="Filter by source type"),
):
    """Raw vector search without LLM generation."""
    from src.rag import search_only

    console.print(f"\n[bold]Search:[/] {query}\n")

    results = search_only(query, top_k=top_k, source_type=source)

    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        console.print(
            Panel(
                f"[dim]{r['text']}[/dim]",
                title=f"[{i}] {meta.get('source_type', '?')} | similarity: {r['similarity']:.4f}",
                subtitle=meta.get("url", ""),
            )
        )


@app.command()
def stats():
    """Show vector store collection statistics."""
    from src.vectorstore import collection_stats

    s = collection_stats()
    console.print(
        Panel(
            f"Collection: [bold]{s['collection']}[/bold]\n"
            f"Total chunks: [green]{s['total_chunks']}[/green]",
            title="Vector Store Stats",
        )
    )


if __name__ == "__main__":
    app()
