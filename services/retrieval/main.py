from __future__ import annotations

import math
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from shared.logging_utils import setup_logger
from shared.metrics import (
    QDRANT_NODE_UP,
    QDRANT_VECTOR_COUNT,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    STAGE_LATENCY,
    metrics_response,
    start_resource_sampler,
)
from shared.schemas import ChunkPayload, RetrieveRequest, RetrieveResponse

SERVICE_NAME = "retrieval"
logger = setup_logger(SERVICE_NAME)

QDRANT_NODES = [n.strip() for n in os.getenv("QDRANT_NODES", "http://qdrant-node1:6333,http://qdrant-node2:6333").split(",") if n.strip()]
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "insurance_policies")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
ENABLE_RERANK = os.getenv("ENABLE_RERANK", "true").lower() == "true"

_clients: dict[str, QdrantClient] = {}
_reranker: TextCrossEncoder | None = None
_rr_index = 0
_rr_lock = threading.Lock()


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _poll_qdrant_health() -> None:
    while True:
        for node_url in QDRANT_NODES:
            client = _clients.get(node_url)
            if not client:
                continue
            try:
                info = client.get_collection(DEFAULT_COLLECTION)
                QDRANT_NODE_UP.labels(node=node_url).set(1)
                if info.points_count is not None:
                    QDRANT_VECTOR_COUNT.labels(collection=DEFAULT_COLLECTION).set(info.points_count)
            except Exception:
                # Try simple collections check to distinguish missing collection vs node down
                try:
                    client.get_collections()
                    QDRANT_NODE_UP.labels(node=node_url).set(1)
                except Exception:
                    QDRANT_NODE_UP.labels(node=node_url).set(0)
        time.sleep(10)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _reranker
    for node_url in QDRANT_NODES:
        _clients[node_url] = QdrantClient(url=node_url, timeout=5.0)
    if ENABLE_RERANK:
        logger.info("Loading cross-encoder reranker", extra={"event": "startup"})
        _reranker = TextCrossEncoder(RERANKER_MODEL)
    start_resource_sampler(SERVICE_NAME)
    threading.Thread(target=_poll_qdrant_health, daemon=True).start()
    logger.info("Retrieval service ready", extra={"event": "ready"})
    yield


app = FastAPI(title="RAGOps Retrieval Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    healthy_nodes = []
    for node_url, client in _clients.items():
        try:
            client.get_collections()
            healthy_nodes.append(node_url)
            QDRANT_NODE_UP.labels(node=node_url).set(1)
        except Exception:
            QDRANT_NODE_UP.labels(node=node_url).set(0)
    if not healthy_nodes:
        raise HTTPException(status_code=503, detail="No healthy Qdrant nodes available")
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "healthy_qdrant_nodes": healthy_nodes,
        "reranker_enabled": _reranker is not None,
        "replica": os.getenv("HOSTNAME", "local"),
    }


@app.get("/metrics")
def metrics():
    return metrics_response()


def _ordered_nodes() -> list[tuple[str, QdrantClient]]:
    global _rr_index
    items = list(_clients.items())
    if not items:
        return []
    with _rr_lock:
        start = _rr_index % len(items)
        _rr_index += 1
    return items[start:] + items[:start]


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(
    req: RetrieveRequest,
    x_request_id: str = Header(default="no-req-id"),
) -> RetrieveResponse:
    t0 = time.perf_counter()
    collection = req.collection_name or DEFAULT_COLLECTION
    candidate_limit = max(req.top_k * 5, 25) if (req.rerank and _reranker is not None) else req.top_k

    points = None
    used_node = ""
    last_err: Exception | None = None

    for node_url, client in _ordered_nodes():
        try:
            if req.hybrid and req.sparse_vector is not None:
                res = client.query_points(
                    collection_name=collection,
                    prefetch=[
                        models.Prefetch(
                            query=req.dense_vector,
                            using="dense",
                            limit=candidate_limit,
                        ),
                        models.Prefetch(
                            query=models.SparseVector(
                                indices=req.sparse_vector.indices,
                                values=req.sparse_vector.values,
                            ),
                            using="sparse",
                            limit=candidate_limit,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=candidate_limit,
                    with_payload=True,
                )
            else:
                res = client.query_points(
                    collection_name=collection,
                    query=req.dense_vector,
                    using="dense",
                    limit=candidate_limit,
                    with_payload=True,
                )
            points = res.points
            used_node = node_url
            QDRANT_NODE_UP.labels(node=node_url).set(1)
            break
        except Exception as exc:
            last_err = exc
            QDRANT_NODE_UP.labels(node=node_url).set(0)
            logger.warning(
                f"Qdrant node {node_url} failed during retrieval, failing over",
                extra={"request_id": x_request_id, "event": "qdrant_failover", "error": str(exc)},
            )

    if points is None:
        REQUEST_COUNT.labels(SERVICE_NAME, "/retrieve", "503").inc()
        raise HTTPException(status_code=503, detail=f"All Qdrant nodes failed: {last_err}")

    chunks: list[ChunkPayload] = []
    for pt in points:
        pl = pt.payload or {}
        chunks.append(
            ChunkPayload(
                chunk_id=str(pl.get("chunk_id", pt.id)),
                document_id=str(pl.get("document_id", "unknown")),
                source_file=str(pl.get("source_file", "unknown")),
                page=int(pl.get("page", 0)),
                section=str(pl.get("section", "General")),
                text=str(pl.get("text", "")),
                doc_hash=str(pl.get("doc_hash", "")),
                doc_version=int(pl.get("doc_version", 1)),
                score=float(pt.score or 0.0),
            )
        )

    if chunks and req.rerank and _reranker is not None:
        raw_scores = list(_reranker.rerank(req.query_text, [c.text for c in chunks]))
        for c, logit in zip(chunks, raw_scores):
            c.score = round(_sigmoid(float(logit)), 4)
        chunks.sort(key=lambda c: c.score, reverse=True)

    chunks = chunks[: req.top_k]
    top_score = max((c.score for c in chunks), default=0.0)

    elapsed_s = time.perf_counter() - t0
    elapsed_ms = round(elapsed_s * 1000, 2)
    REQUEST_COUNT.labels(SERVICE_NAME, "/retrieve", "200").inc()
    REQUEST_LATENCY.labels(SERVICE_NAME, "/retrieve").observe(elapsed_s)
    STAGE_LATENCY.labels(SERVICE_NAME, "retrieval").observe(elapsed_s)

    logger.info(
        "Retrieved chunks",
        extra={
            "request_id": x_request_id,
            "duration_ms": elapsed_ms,
            "event": "retrieve_success",
            "retrieved_doc_ids": [f"{c.document_id}#p{c.page}" for c in chunks],
            "replica": os.getenv("HOSTNAME", "local"),
            "extra_data": {"qdrant_node": used_node, "top_score": top_score, "count": len(chunks)},
        },
    )

    return RetrieveResponse(
        chunks=chunks,
        top_score=top_score,
        qdrant_node_used=used_node,
        processing_ms=elapsed_ms,
    )
