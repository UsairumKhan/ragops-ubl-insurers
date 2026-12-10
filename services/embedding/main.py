from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, Header, HTTPException
from fastembed import SparseTextEmbedding, TextEmbedding

from shared.chunking import clean_text
from shared.logging_utils import setup_logger
from shared.metrics import (
    CACHE_EVENTS_TOTAL,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    STAGE_LATENCY,
    metrics_response,
    start_resource_sampler,
)
from shared.schemas import EmbedRequest, EmbedResponse, SparseVectorData

SERVICE_NAME = "embedding"
logger = setup_logger(SERVICE_NAME)

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
SPARSE_MODEL_NAME = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

_dense_model: TextEmbedding | None = None
_sparse_model: SparseTextEmbedding | None = None
_redis_client: redis.Redis | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _dense_model, _sparse_model, _redis_client
    logger.info("Loading embedding models", extra={"event": "startup"})
    _dense_model = TextEmbedding(EMBEDDING_MODEL_NAME)
    _sparse_model = SparseTextEmbedding(SPARSE_MODEL_NAME)
    if ENABLE_CACHE:
        try:
            _redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=1.5)
            _redis_client.ping()
        except Exception as exc:
            logger.warning(f"Redis unavailable, continuing without cache: {exc}", extra={"event": "redis_init_warn"})
            _redis_client = None
    start_resource_sampler(SERVICE_NAME)
    logger.info("Embedding service ready", extra={"event": "ready"})
    yield


app = FastAPI(title="RAGOps Embedding Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    ready = _dense_model is not None and _sparse_model is not None
    if not ready:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "model": EMBEDDING_MODEL_NAME,
        "sparse_model": SPARSE_MODEL_NAME,
        "replica": os.getenv("HOSTNAME", "local"),
    }


@app.get("/metrics")
def metrics():
    return metrics_response()


def _cache_key(text: str, is_query: bool, include_sparse: bool) -> str:
    digest = hashlib.sha256(f"{EMBEDDING_MODEL_NAME}:{is_query}:{include_sparse}:{text}".encode("utf-8")).hexdigest()
    return f"emb:{digest}"


@app.post("/embed", response_model=EmbedResponse)
def embed(
    req: EmbedRequest,
    x_request_id: str = Header(default="no-req-id"),
) -> EmbedResponse:
    if _dense_model is None or _sparse_model is None:
        REQUEST_COUNT.labels(SERVICE_NAME, "/embed", "503").inc()
        raise HTTPException(status_code=503, detail="Embedding models initializing")

    t0 = time.perf_counter()
    cleaned_texts = [clean_text(t) or " " for t in req.texts]

    dense_results: list[list[float] | None] = [None] * len(cleaned_texts)
    sparse_results: list[SparseVectorData | None] = [None] * len(cleaned_texts)
    miss_indices: list[int] = []
    cache_hits = 0

    if _redis_client is not None:
        keys = [_cache_key(t, req.is_query, req.include_sparse) for t in cleaned_texts]
        try:
            cached_vals = _redis_client.mget(keys)
            for idx, raw in enumerate(cached_vals):
                if raw:
                    obj = json.loads(raw)
                    dense_results[idx] = obj["dense"]
                    if req.include_sparse and obj.get("sparse"):
                        sparse_results[idx] = SparseVectorData(**obj["sparse"])
                    cache_hits += 1
                    CACHE_EVENTS_TOTAL.labels(SERVICE_NAME, "embedding", "hit").inc()
                else:
                    miss_indices.append(idx)
                    CACHE_EVENTS_TOTAL.labels(SERVICE_NAME, "embedding", "miss").inc()
        except Exception:
            miss_indices = list(range(len(cleaned_texts)))
    else:
        miss_indices = list(range(len(cleaned_texts)))

    if miss_indices:
        miss_texts = [cleaned_texts[i] for i in miss_indices]
        if req.is_query:
            dense_embs = [vec.tolist() for vec in _dense_model.query_embed(miss_texts)]
        else:
            dense_embs = [vec.tolist() for vec in _dense_model.embed(miss_texts)]

        sparse_embs = (
            list(_sparse_model.embed(miss_texts)) if req.include_sparse else [None] * len(miss_texts)
        )

        pipe = _redis_client.pipeline() if _redis_client is not None else None
        for pos, orig_idx in enumerate(miss_indices):
            d_vec = dense_embs[pos]
            dense_results[orig_idx] = d_vec
            s_vec = None
            if sparse_embs[pos] is not None:
                s_vec = SparseVectorData(
                    indices=sparse_embs[pos].indices.tolist(),
                    values=sparse_embs[pos].values.tolist(),
                )
                sparse_results[orig_idx] = s_vec
            if pipe is not None:
                payload = {
                    "dense": d_vec,
                    "sparse": s_vec.model_dump() if s_vec else None,
                }
                pipe.setex(
                    _cache_key(cleaned_texts[orig_idx], req.is_query, req.include_sparse),
                    CACHE_TTL_SECONDS,
                    json.dumps(payload),
                )
        if pipe is not None:
            try:
                pipe.execute()
            except Exception:
                pass

    elapsed_s = time.perf_counter() - t0
    elapsed_ms = round(elapsed_s * 1000, 2)
    REQUEST_COUNT.labels(SERVICE_NAME, "/embed", "200").inc()
    REQUEST_LATENCY.labels(SERVICE_NAME, "/embed").observe(elapsed_s)
    STAGE_LATENCY.labels(SERVICE_NAME, "embedding").observe(elapsed_s)

    logger.info(
        "Generated embeddings",
        extra={
            "request_id": x_request_id,
            "duration_ms": elapsed_ms,
            "event": "embed_success",
            "replica": os.getenv("HOSTNAME", "local"),
            "extra_data": {"batch_size": len(req.texts), "cache_hits": cache_hits},
        },
    )

    return EmbedResponse(
        dense_vectors=[v for v in dense_results if v is not None],
        sparse_vectors=(
            [s for s in sparse_results if s is not None] if req.include_sparse else None
        ),
        model=EMBEDDING_MODEL_NAME,
        cache_hits=cache_hits,
        processing_ms=elapsed_ms,
    )
