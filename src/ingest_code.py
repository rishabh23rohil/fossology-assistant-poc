"""Ingest FOSSology source code comments using Nirjas.

Clones a shallow copy of the FOSSology repo (or uses a local path),
then uses Nirjas to extract comments from PHP, C, and Python files.
Each comment block becomes a separate chunk with file path and line metadata.
"""

import os
import subprocess
import tempfile
from pathlib import Path

from nirjas import extract as nirjas_extract


# File extensions Nirjas handles that are relevant to FOSSology
RELEVANT_EXTENSIONS = {".php", ".c", ".h", ".py", ".cpp", ".hpp", ".java", ".js"}

# Subdirectories of interest in the FOSSology repo
AGENT_DIRS = [
    "src/nomos",
    "src/monk",
    "src/copyright",
    "src/ojo",
    "src/reuser",
    "src/scheduler",
    "src/lib",
    "src/www",
    "src/atarashi",
    "src/reso",
]


def clone_fossology(target_dir: str = None) -> str:
    """Shallow-clone the FOSSology repo. Returns the local path."""
    if target_dir and os.path.isdir(os.path.join(target_dir, "src")):
        print(f"  [code] Using existing FOSSology clone at {target_dir}")
        return target_dir

    clone_dir = target_dir or os.path.join(tempfile.gettempdir(), "fossology-clone")
    if os.path.isdir(os.path.join(clone_dir, "src")):
        print(f"  [code] Using cached clone at {clone_dir}")
        return clone_dir

    print(f"  [code] Shallow-cloning FOSSology into {clone_dir} ...")
    subprocess.run(
        [
            "git", "clone", "--depth", "1",
            "https://github.com/fossology/fossology.git",
            clone_dir,
        ],
        check=True,
        capture_output=True,
    )
    return clone_dir


def find_source_files(repo_dir: str) -> list[str]:
    """Find relevant source files within FOSSology agent directories."""
    files = []
    for agent_dir in AGENT_DIRS:
        full_path = os.path.join(repo_dir, agent_dir)
        if not os.path.isdir(full_path):
            continue
        for root, _, filenames in os.walk(full_path):
            for fname in filenames:
                if Path(fname).suffix in RELEVANT_EXTENSIONS:
                    files.append(os.path.join(root, fname))
    return files


def extract_comments(file_path: str, repo_dir: str) -> list[dict]:
    """Extract comments from a single source file using Nirjas.

    Returns a list of chunks, one per comment block.
    """
    try:
        result = nirjas_extract(file_path)
    except Exception:
        return []

    if result is None:
        return []

    # nirjas_extract returns a ScanOutput object (or dict)
    if hasattr(result, "get_dict"):
        data = result.get_dict()
    elif isinstance(result, dict):
        data = result
    else:
        return []

    rel_path = os.path.relpath(file_path, repo_dir)
    lang = data.get("metadata", {}).get("lang", "Unknown") if isinstance(data.get("metadata"), dict) else "Unknown"
    chunks = []

    # Single-line comments
    for comment in data.get("single_line_comment", []):
        if isinstance(comment, dict):
            text = comment.get("comment", "").strip()
            line = comment.get("line_number", 0)
        elif hasattr(comment, "comment"):
            text = comment.comment.strip()
            line = getattr(comment, "line_number", 0)
        else:
            continue
        if text and len(text) > 10:  # skip trivial comments
            chunks.append(_make_code_chunk(rel_path, lang, text, line, line, repo_dir))

    # Consecutive single-line comments (grouped)
    for comment in data.get("cont_single_line_comment", []):
        if isinstance(comment, dict):
            text = comment.get("comment", "").strip()
            start = comment.get("start_line", 0)
            end = comment.get("end_line", 0)
        elif hasattr(comment, "comment"):
            text = comment.comment.strip()
            start = getattr(comment, "start_line", 0)
            end = getattr(comment, "end_line", 0)
        else:
            continue
        if text and len(text) > 10:
            chunks.append(_make_code_chunk(rel_path, lang, text, start, end, repo_dir))

    # Multi-line comments
    for comment in data.get("multi_line_comment", []):
        if isinstance(comment, dict):
            text = comment.get("comment", "").strip()
            start = comment.get("start_line", 0)
            end = comment.get("end_line", 0)
        elif hasattr(comment, "comment"):
            text = comment.comment.strip()
            start = getattr(comment, "start_line", 0)
            end = getattr(comment, "end_line", 0)
        else:
            continue
        if text and len(text) > 10:
            chunks.append(_make_code_chunk(rel_path, lang, text, start, end, repo_dir))

    return chunks


def _make_code_chunk(
    rel_path: str, lang: str, text: str, start_line: int, end_line: int, repo_dir: str
) -> dict:
    return {
        "text": f"[{lang}] {rel_path}:{start_line}-{end_line}\n\n{text}",
        "metadata": {
            "source_type": "code_comment",
            "file_path": rel_path,
            "language": lang,
            "start_line": start_line,
            "end_line": end_line,
            "url": f"https://github.com/fossology/fossology/blob/master/{rel_path}#L{start_line}-L{end_line}",
        },
    }


def ingest_code(repo_dir: str = None) -> list[dict]:
    """Clone FOSSology (if needed), extract comments with Nirjas, return chunks."""
    repo_dir = clone_fossology(repo_dir)
    files = find_source_files(repo_dir)
    print(f"  [code] Found {len(files)} source files to process")

    all_chunks = []
    for fpath in files:
        chunks = extract_comments(fpath, repo_dir)
        all_chunks.extend(chunks)

    print(f"  [code] Total: {len(all_chunks)} comment chunks from {len(files)} files")
    return all_chunks
