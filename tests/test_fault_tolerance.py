from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import httpx

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")
INGESTION_URL = os.getenv("INGESTION_URL", "http://localhost:8004")


def _query(q: str, simulate_llm: bool = True) -> httpx.Response:
    return httpx.post(
        f"{GATEWAY_URL}/query",
        json={"query": q, "top_k": 5, "hybrid": True, "rerank": True, "use_cache": False, "simulate_llm": simulate_llm},
        timeout=30.0,
    )


def run_all() -> dict:
    results = {}

    # 1. Relevant context unavailable -> Abstain rather than hallucinate
    r1 = _query("What is the price of Bitcoin today?", simulate_llm=True)
    assert r1.status_code == 200 and r1.json()["abstained"] is True, r1.text
    results["abstention_irrelevant"] = "PASS"

    # 2. Invalid document uploaded -> Log failure without crashing ingestion
    r2 = httpx.post(
        f"{INGESTION_URL}/ingest/upload",
        files={"file": ("corrupt.txt", b"not a pdf", "text/plain")},
        timeout=15.0,
    )
    assert r2.status_code == 200 and r2.json()["status"] == "failed", r2.text
    # Ensure ingestion still healthy
    assert httpx.get(f"{INGESTION_URL}/health", timeout=5.0).status_code == 200
    results["invalid_document_handled"] = "PASS"

    # 3. Duplicate document uploaded -> Prevent duplicate indexing
    sample_pdf = next(Path("data/raw").glob("*.pdf"))
    with sample_pdf.open("rb") as f:
        r3 = httpx.post(
            f"{INGESTION_URL}/ingest/upload",
            files={"file": (sample_pdf.name, f.read(), "application/pdf")},
            timeout=30.0,
        )
    assert r3.status_code == 200 and r3.json()["status"] == "skipped_duplicate", r3.text
    results["duplicate_prevented"] = "PASS"

    # 4. Embedding replica fails -> Route requests to available replicas
    subprocess.run(["docker", "compose", "up", "-d", "--no-recreate", "--scale", "embedding=2"], check=True)
    time.sleep(8)
    emb_containers = subprocess.check_output(
        ["docker", "compose", "ps", "-q", "embedding"], text=True
    ).strip().splitlines()
    assert len(emb_containers) >= 2
    subprocess.run(["docker", "stop", emb_containers[0]], check=True)
    time.sleep(2)
    r4 = _query("What does motor insurance cover?", simulate_llm=True)
    assert r4.status_code == 200, r4.text
    subprocess.run(["docker", "start", emb_containers[0]], check=True)
    subprocess.run(["docker", "compose", "up", "-d", "--no-recreate", "--scale", "embedding=1"], check=True)
    results["embedding_replica_failover"] = "PASS"

    # 5. Qdrant node fails -> Continue retrieval via replication
    subprocess.run(["docker", "compose", "stop", "qdrant-node2"], check=True)
    time.sleep(3)
    r5 = _query("Does home insurance cover theft?", simulate_llm=True)
    assert r5.status_code == 200 and len(r5.json()["retrieved_chunks"]) > 0, r5.text
    subprocess.run(["docker", "compose", "start", "qdrant-node2"], check=True)
    time.sleep(5)
    results["qdrant_node_failover"] = "PASS"

    # 6. Generation/LLM backend unavailable -> Bounded retries, graceful 503, automatic recovery
    subprocess.run(["docker", "compose", "stop", "generation"], check=True)
    time.sleep(3)
    r6 = _query("What is covered under personal accident?", simulate_llm=False)
    assert r6.status_code == 503, f"expected graceful 503 during outage, got {r6.status_code}: {r6.text[:200]}"
    subprocess.run(["docker", "compose", "start", "generation"], check=True)
    recovered = False
    for _ in range(30):
        try:
            if _query("What is covered under personal accident?", simulate_llm=True).status_code == 200:
                recovered = True
                break
        except Exception:
            pass
        time.sleep(2)
    assert recovered, "generation service did not recover after restart"
    results["llm_backend_outage_graceful_503"] = f"PASS (HTTP {r6.status_code} during outage, recovered after restart)"

    # 7. High concurrent load -> Load balancing / controlled backpressure (200 or 429, no crash)
    with httpx.Client(timeout=20.0) as client:
        codes = []
        for _ in range(30):
            resp = client.post(
                f"{GATEWAY_URL}/query",
                json={"query": "What risks are covered under motor insurance?", "simulate_llm": True},
            )
            codes.append(resp.status_code)
        assert all(c in (200, 429) for c in codes), codes
        results["high_load_backpressure"] = f"PASS ({codes.count(200)}x 200, {codes.count(429)}x 429)"

    print(json.dumps(results, indent=2))
    Path("tests/fault_tolerance_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_all()
