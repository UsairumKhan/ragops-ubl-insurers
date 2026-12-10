from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)
    include_sparse: bool = True
    is_query: bool = False


class SparseVectorData(BaseModel):
    indices: list[int]
    values: list[float]


class EmbedResponse(BaseModel):
    dense_vectors: list[list[float]]
    sparse_vectors: list[SparseVectorData] | None = None
    model: str
    cache_hits: int = 0
    processing_ms: float


class ChunkPayload(BaseModel):
    chunk_id: str
    document_id: str
    source_file: str
    page: int
    section: str
    text: str
    doc_hash: str
    doc_version: int = 1
    score: float = 0.0


class RetrieveRequest(BaseModel):
    query_text: str
    dense_vector: list[float]
    sparse_vector: SparseVectorData | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    hybrid: bool = True
    rerank: bool = True
    collection_name: str | None = None


class RetrieveResponse(BaseModel):
    chunks: list[ChunkPayload]
    top_score: float
    qdrant_node_used: str
    processing_ms: float


class GenerateRequest(BaseModel):
    query: str
    chunks: list[ChunkPayload]
    request_id: str
    simulate_llm: bool = False
    model_override: str | None = None
    abstention_threshold: float = 0.42


class Citation(BaseModel):
    document_id: str
    source_file: str
    page: int
    section: str
    score: float


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[Citation]
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    processing_ms: float


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    hybrid: bool = True
    rerank: bool = True
    use_cache: bool = True
    simulate_llm: bool = False
    collection_name: str | None = None


class QueryResponse(BaseModel):
    request_id: str
    query: str
    answer: str
    abstained: bool
    citations: list[Citation]
    retrieved_chunks: list[ChunkPayload] = []
    cache_hit: bool = False
    timings_ms: dict[str, float]
    tokens: dict[str, int]
    estimated_cost_usd: float
    model: str


class IngestRequest(BaseModel):
    directory: str = "/data/raw"
    chunk_size: int = Field(default=512, ge=128, le=2048)
    chunk_overlap: int = Field(default=51, ge=0, le=512)
    collection_name: str | None = None
    force_reindex: bool = False


class IngestFileResult(BaseModel):
    file_name: str
    document_id: str
    status: Literal["indexed", "skipped_duplicate", "updated_version", "failed"]
    chunks_indexed: int = 0
    doc_version: int = 1
    error: str | None = None


class IngestResponse(BaseModel):
    request_id: str
    total_files: int
    indexed_files: int
    skipped_files: int
    failed_files: int
    total_chunks_indexed: int
    duration_ms: float
    results: list[IngestFileResult]
