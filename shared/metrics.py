from __future__ import annotations

import os
import threading
import time

import psutil
from prometheus_client import Counter, Gauge, Histogram, REGISTRY, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Response

# Common service metrics
REQUEST_COUNT = Counter(
    "rag_requests_total",
    "Total HTTP/business requests handled by service",
    ["service", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "rag_request_duration_seconds",
    "Request duration in seconds",
    ["service", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0),
)
STAGE_LATENCY = Histogram(
    "rag_stage_duration_seconds",
    "Latency per RAG pipeline stage",
    ["service", "stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0),
)
TOKENS_TOTAL = Counter(
    "rag_llm_tokens_total",
    "Total LLM tokens consumed",
    ["service", "model", "direction"],
)
LLM_COST_USD_TOTAL = Counter(
    "rag_llm_cost_usd_total",
    "Estimated LLM API cost in USD",
    ["service", "model"],
)
INGESTION_CHUNKS_TOTAL = Counter(
    "rag_ingestion_chunks_total",
    "Total chunks indexed by ingestion",
    ["status"],
)
INGESTION_DOCS_TOTAL = Counter(
    "rag_ingestion_documents_total",
    "Total documents processed by ingestion",
    ["status"],
)
CACHE_EVENTS_TOTAL = Counter(
    "rag_cache_events_total",
    "Cache hits and misses",
    ["service", "cache_type", "result"],
)
ABSTENTIONS_TOTAL = Counter(
    "rag_abstentions_total",
    "Total queries abstained due to insufficient context",
    ["reason"],
)
SERVICE_CPU_PERCENT = Gauge(
    "rag_service_cpu_percent",
    "Process CPU utilization percentage",
    ["service", "replica"],
)
SERVICE_MEMORY_BYTES = Gauge(
    "rag_service_memory_bytes",
    "Process RSS memory in bytes",
    ["service", "replica"],
)
QDRANT_VECTOR_COUNT = Gauge(
    "rag_qdrant_vector_count",
    "Observed vector count in Qdrant collection",
    ["collection"],
)
QDRANT_NODE_UP = Gauge(
    "rag_qdrant_node_up",
    "Whether a Qdrant node is reachable (1=up, 0=down)",
    ["node"],
)


def start_resource_sampler(service_name: str, interval_s: float = 5.0) -> None:
    replica = os.getenv("HOSTNAME", "local")
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    def _loop() -> None:
        while True:
            try:
                SERVICE_CPU_PERCENT.labels(service=service_name, replica=replica).set(
                    proc.cpu_percent(interval=None)
                )
                SERVICE_MEMORY_BYTES.labels(service=service_name, replica=replica).set(
                    proc.memory_info().rss
                )
            except Exception:
                pass
            time.sleep(interval_s)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()


def metrics_response() -> Response:
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
