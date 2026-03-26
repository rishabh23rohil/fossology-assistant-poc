"""Ingest FOSSology GitHub wiki pages into chunks with metadata.

Fetches wiki pages via the GitHub API, splits by section headers,
and returns structured chunks ready for embedding.
"""

import re
import requests
from typing import Optional

from src.config import GITHUB_TOKEN


WIKI_API_URL = "https://api.github.com/repos/fossology/fossology/wiki"
WIKI_CONTENTS_URL = (
    "https://api.github.com/repos/fossology/fossology.wiki/git/trees/master"
)
WIKI_RAW_URL = (
    "https://raw.githubusercontent.com/wiki/fossology/fossology/{page}.md"
)

# Known important wiki pages (fallback if API listing fails)
KNOWN_WIKI_PAGES = [
    "Home",
    "Install-from-Source",
    "Docker",
    "Configuration",
    "REST-API",
    "Agents",
    "Nomos",
    "Monk",
    "Copyright-Agent",
    "Ojo-Agent",
    "Reuse-Agent",
    "Getting-Started",
    "Scheduler",
    "License-Administration",
    "Clearing",
    "Upload",
    "User-Documentation",
    "Developer-Guide",
]


def _headers() -> dict:
    h = {"Accept": "application/vnd.github.v3+json"}
    if GITHUB_TOKEN:
        h["Authorization"] = f"token {GITHUB_TOKEN}"
    return h


def list_wiki_pages() -> list[str]:
    """List wiki page names from the wiki repo tree."""
    try:
        resp = requests.get(
            WIKI_CONTENTS_URL, headers=_headers(), params={"recursive": "1"}, timeout=30
        )
        resp.raise_for_status()
        tree = resp.json().get("tree", [])
        pages = []
        for item in tree:
            if item["path"].endswith(".md"):
                pages.append(item["path"].replace(".md", ""))
        return pages if pages else KNOWN_WIKI_PAGES
    except Exception:
        return KNOWN_WIKI_PAGES


def fetch_wiki_page(page_name: str) -> Optional[str]:
    """Fetch raw markdown content of a single wiki page."""
    url = WIKI_RAW_URL.format(page=page_name)
    try:
        resp = requests.get(url, headers=_headers(), timeout=30)
        if resp.status_code == 200:
            return resp.text
        return None
    except Exception:
        return None


def chunk_by_section(page_name: str, markdown: str) -> list[dict]:
    """Split a markdown page into chunks by section headers.

    Each chunk contains:
      - text: the section content
      - metadata: source_type, page, section, url
    """
    lines = markdown.split("\n")
    chunks = []
    current_section = "Introduction"
    current_lines: list[str] = []

    for line in lines:
        header_match = re.match(r"^(#{1,4})\s+(.+)", line)
        if header_match:
            # Save previous section
            text = "\n".join(current_lines).strip()
            if text:
                chunks.append(_make_chunk(page_name, current_section, text))
            current_section = header_match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    # Save last section
    text = "\n".join(current_lines).strip()
    if text:
        chunks.append(_make_chunk(page_name, current_section, text))

    return chunks


def _make_chunk(page_name: str, section: str, text: str) -> dict:
    return {
        "text": f"# {page_name} > {section}\n\n{text}",
        "metadata": {
            "source_type": "wiki",
            "page": page_name,
            "section": section,
            "url": f"https://github.com/fossology/fossology/wiki/{page_name}",
        },
    }


def ingest_wiki() -> list[dict]:
    """Fetch all wiki pages, chunk them, and return the list of chunks."""
    pages = list_wiki_pages()
    all_chunks = []
    for page in pages:
        content = fetch_wiki_page(page)
        if content:
            chunks = chunk_by_section(page, content)
            all_chunks.extend(chunks)
            print(f"  [wiki] {page}: {len(chunks)} chunks")
    print(f"  [wiki] Total: {len(all_chunks)} chunks from {len(pages)} pages")
    return all_chunks
