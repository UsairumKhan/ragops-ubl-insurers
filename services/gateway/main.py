from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, HTTPException

from shared.chunking import clean_text
from shared.http_client import post_with_failover
from shared.logging_utils import setup_logger
from shared.metrics import (
    CACHE_EVENTS_TOTAL,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    STAGE_LATENCY,
    metrics_response,
    start_resource_sampler,
)
from shared.schemas import (
    ChunkPayload,
    IngestRequest,
    QueryRequest,
    QueryResponse,
    SparseVectorData,
)

SERVICE_NAME = "gateway"
logger = setup_logger(SERVICE_NAME)

EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://embedding:8001")
RETRIEVAL_URL = os.getenv("RETRIEVAL_URL", "http://retrieval:8002")
GENERATION_URL = os.getenv("GENERATION_URL", "http://generation:8003")
INGESTION_URL = os.getenv("INGESTION_URL", "http://ingestion:8004")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
ABSTENTION_THRESHOLD = float(os.getenv("ABSTENTION_SCORE_THRESHOLD", "0.42"))

_redis_client: redis.Redis | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _redis_client
    if ENABLE_CACHE:
        try:
            _redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=1.5)
            _redis_client.ping()
        except Exception as exc:
            logger.warning(f"Redis cache unavailable: {exc}", extra={"event": "redis_init_warn"})
            _redis_client = None
    start_resource_sampler(SERVICE_NAME)
    logger.info("Gateway service ready", extra={"event": "ready"})
    yield


app = FastAPI(title="RAGOps Online API Gateway", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "replica": os.getenv("HOSTNAME", "local"),
    }


@app.get("/metrics")
def metrics():
    return metrics_response()


def _query_cache_key(req: QueryRequest) -> str:
    norm = clean_text(req.query).lower()
    col = req.collection_name or "default"
    raw = f"{norm}|{req.top_k}|{req.hybrid}|{req.rerank}|{req.simulate_llm}|{col}"
    return f"rag_resp:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    t_total = time.perf_counter()
    request_id = str(uuid.uuid4())
    headers = {"X-Request-ID": request_id}

    cache_key = _query_cache_key(req)
    if req.use_cache and _redis_client is not None:
        try:
            cached = _redis_client.get(cache_key)
            if cached:
                CACHE_EVENTS_TOTAL.labels(SERVICE_NAME, "query", "hit").inc()
                data = json.loads(cached)
                data["request_id"] = request_id
                data["cache_hit"] = True
                data["timings_ms"]["total"] = round((time.perf_counter() - t_total) * 1000, 2)
                REQUEST_COUNT.labels(SERVICE_NAME, "/query", "200").inc()
                REQUEST_LATENCY.labels(SERVICE_NAME, "/query").observe(time.perf_counter() - t_total)
                return QueryResponse(**data)
            CACHE_EVENTS_TOTAL.labels(SERVICE_NAME, "query", "miss").inc()
        except Exception:
            pass

    try:
        # 1. Embed query
        t_emb = time.perf_counter()
        emb_resp = await post_with_failover(
            EMBEDDING_URL,
            "/embed",
            {"texts": [req.query], "include_sparse": req.hybrid, "is_query": True},
            timeout=15.0,
            headers=headers,
        )
        emb_resp.raise_for_status()
        emb_data = emb_resp.json()
        emb_ms = round((time.perf_counter() - t_emb) * 1000, 2)

        dense_vec = emb_data["dense_vectors"][0]
        sparse_vec = SparseVectorData(**emb_data["sparse_vectors"][0]) if emb_data.get("sparse_vectors") else None

        # 2. Retrieve from Qdrant cluster
        t_ret = time.perf_counter()
        ret_resp = await post_with_failover(
            RETRIEVAL_URL,
            "/retrieve",
            {
                "query_text": req.query,
                "dense_vector": dense_vec,
                "sparse_vector": sparse_vec.model_dump() if sparse_vec else None,
                "top_k": req.top_k,
                "hybrid": req.hybrid,
                "rerank": req.rerank,
                "collection_name": req.collection_name,
            },
            timeout=15.0,
            headers=headers,
        )
        ret_resp.raise_for_status()
        ret_data = ret_resp.json()
        ret_ms = round((time.perf_counter() - t_ret) * 1000, 2)
        chunks = [ChunkPayload(**c) for c in ret_data["chunks"]]

        # 3. Generate grounded answer or abstain
        t_gen = time.perf_counter()
        threshold = ABSTENTION_THRESHOLD if req.rerank else 0.30
        gen_resp = await post_with_failover(
            GENERATION_URL,
            "/generate",
            {
                "query": req.query,
                "chunks": [c.model_dump() for c in chunks],
                "request_id": request_id,
                "simulate_llm": req.simulate_llm,
                "abstention_threshold": threshold,
            },
            timeout=35.0,
            headers=headers,
        )
        gen_resp.raise_for_status()
        gen_data = gen_resp.json()
        gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)
    except Exception as exc:
        elapsed_s = time.perf_counter() - t_total
        REQUEST_COUNT.labels(SERVICE_NAME, "/query", "503").inc()
        REQUEST_LATENCY.labels(SERVICE_NAME, "/query").observe(elapsed_s)
        logger.error(
            "Pipeline error while handling query",
            extra={"request_id": request_id, "duration_ms": round(elapsed_s * 1000, 2), "event": "query_failed", "error": str(exc)},
        )
        raise HTTPException(status_code=503, detail=f"RAG pipeline error: {exc}")

    total_s = time.perf_counter() - t_total
    total_ms = round(total_s * 1000, 2)
    REQUEST_COUNT.labels(SERVICE_NAME, "/query", "200").inc()
    REQUEST_LATENCY.labels(SERVICE_NAME, "/query").observe(total_s)
    STAGE_LATENCY.labels(SERVICE_NAME, "end_to_end").observe(total_s)

    response = QueryResponse(
        request_id=request_id,
        query=req.query,
        answer=gen_data["answer"],
        abstained=gen_data["abstained"],
        citations=gen_data["citations"],
        retrieved_chunks=chunks,
        cache_hit=False,
        timings_ms={
            "embedding": emb_ms,
            "retrieval": ret_ms,
            "generation": gen_ms,
            "total": total_ms,
        },
        tokens={
            "input": gen_data["input_tokens"],
            "output": gen_data["output_tokens"],
        },
        estimated_cost_usd=gen_data["estimated_cost_usd"],
        model=gen_data["model"],
    )

    if req.use_cache and _redis_client is not None:
        try:
            _redis_client.setex(cache_key, CACHE_TTL_SECONDS, response.model_dump_json())
        except Exception:
            pass

    logger.info(
        "Completed query",
        extra={
            "request_id": request_id,
            "duration_ms": total_ms,
            "event": "query_success",
            "retrieved_doc_ids": [f"{c.document_id}#p{c.page}" for c in chunks],
            "replica": os.getenv("HOSTNAME", "local"),
            "extra_data": {"abstained": response.abstained, "timings_ms": response.timings_ms},
        },
    )
    return response


@app.post("/ingest/trigger")
async def trigger_ingest(req: IngestRequest) -> dict:
    resp = await post_with_failover(
        INGESTION_URL,
        "/ingest",
        req.model_dump(),
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()
