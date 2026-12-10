from __future__ import annotations

import json
from pathlib import Path

from shared.chunking import build_document_chunks, chunk_text_tokens, clean_text, compute_sha256
from shared.logging_utils import _redact
from shared.schemas import ChunkPayload, GenerateRequest, QueryRequest


def test_clean_text_normalization():
    raw = "Motor   Insurance\r\n\r\n\r\nCov-\nerage   Details\x00"
    assert clean_text(raw) == "Motor Insurance\nCoverage Details"


def test_chunk_text_tokens_overlap_and_size():
    words = [f"word{i}." if i % 20 == 0 else f"word{i}" for i in range(1, 300)]
    text = " ".join(words)
    chunks = chunk_text_tokens(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.split()) <= 105


def test_build_document_chunks_metadata_and_deterministic_id():
    pages = [(1, "MOTOR POLICY\nCovers accidental damage."), (2, "EXCLUSIONS\nWar is excluded.")]
    c1 = build_document_chunks(pages, "Motor-Insurance", "Motor-Insurance.pdf", "abc123def456", doc_version=1)
    c2 = build_document_chunks(pages, "Motor-Insurance", "Motor-Insurance.pdf", "abc123def456", doc_version=1)
    assert len(c1) == 2
    assert c1[0].chunk_id == c2[0].chunk_id
    assert c1[0].page == 1
    assert c1[1].section == "EXCLUSIONS"


def test_sha256_deduplication_hash():
    assert compute_sha256(b"policy-v1") == compute_sha256(b"policy-v1")
    assert compute_sha256(b"policy-v1") != compute_sha256(b"policy-v2")


def test_log_secret_redaction():
    sample = {"api_key": "supersecret", "msg": "Bearer AIzaSyDummyKeyValue1234567890123456"}
    redacted = _redact(sample)
    assert redacted["api_key"] == "***REDACTED***"
    assert "AIzaSy" not in redacted["msg"]


def test_schemas_valid():
    q = QueryRequest(query="What does motor insurance cover?")
    assert q.top_k == 5
    g = GenerateRequest(
        query="test",
        chunks=[
            ChunkPayload(
                chunk_id="1",
                document_id="doc",
                source_file="doc.pdf",
                page=1,
                section="General",
                text="Sample text",
                doc_hash="abc",
                score=0.8,
            )
        ],
        request_id="req-1",
    )
    assert g.chunks[0].score == 0.8


def test_eval_dataset_minimum_counts():
    ds_path = Path("eval/dataset.json")
    if ds_path.exists():
        data = json.loads(ds_path.read_text(encoding="utf-8"))
        assert len(data) >= 50
