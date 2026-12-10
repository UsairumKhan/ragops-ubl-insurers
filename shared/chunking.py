from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    source_file: str
    page: int
    section: str
    text: str
    doc_hash: str
    doc_version: int = 1


_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_HEADER_RE = re.compile(
    r"^(?:SECTION|CLAUSE|PART|ARTICLE|BENEFIT|EXCLUSION|DEFINITIONS?|CONDITIONS?|SCHEDULE|[0-9]+(?:\.[0-9]+)*[.)]?\s+[A-Z][A-Za-z0-9 ,/&()-]{2,60})$",
    re.MULTILINE,
)


def clean_text(raw: str) -> str:
    """Deterministic text normalization shared across offline & online pipelines."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    # Fix hyphenated line-breaks common in PDFs
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(line for line in lines if line)
    return _MULTI_NL_RE.sub("\n\n", cleaned).strip()


def detect_section(page_text: str, fallback: str = "General") -> str:
    for line in page_text.split("\n")[:15]:
        stripped = line.strip()
        if 4 <= len(stripped) <= 80 and (
            _HEADER_RE.match(stripped) or (stripped.isupper() and any(c.isalpha() for c in stripped))
        ):
            return stripped[:80]
    return fallback


def compute_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def chunk_text_tokens(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 51,
) -> list[str]:
    """Word/token-approximated sliding window chunker with sentence boundary awareness.

    1 token ~ 0.75 words in English insurance prose, so we split by whitespace tokens
    with configurable window and overlap, snapping ends near sentence boundaries when close.
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        # Try to snap cleanly to a sentence end in the last 15% of the window
        if end < len(words):
            lookback = max(start + int(chunk_size * 0.85), start + 1)
            for idx in range(end - 1, lookback - 1, -1):
                if words[idx].endswith((".", "!", "?", ";")):
                    end = idx + 1
                    break
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start += step
    return chunks


def build_document_chunks(
    pages: list[tuple[int, str]],
    document_id: str,
    source_file: str,
    doc_hash: str,
    doc_version: int = 1,
    chunk_size: int = 512,
    chunk_overlap: int = 51,
) -> list[TextChunk]:
    results: list[TextChunk] = []
    current_section = "General"
    chunk_seq = 0
    for page_num, raw_page in pages:
        cleaned = clean_text(raw_page)
        if not cleaned:
            continue
        current_section = detect_section(cleaned, fallback=current_section)
        for piece in chunk_text_tokens(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            deterministic_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{document_id}:{doc_hash[:12]}:{page_num}:{chunk_seq}",
                )
            )
            results.append(
                TextChunk(
                    chunk_id=deterministic_id,
                    document_id=document_id,
                    source_file=source_file,
                    page=page_num,
                    section=current_section,
                    text=piece,
                    doc_hash=doc_hash,
                    doc_version=doc_version,
                )
            )
            chunk_seq += 1
    return results
