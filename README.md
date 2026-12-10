# Scalable Production RAG System with RAGOps (UBL Insurers Policy QA)

A production-oriented, horizontally scalable Retrieval-Augmented Generation (RAG) system built over real **UBL Insurers Policy Wordings** PDFs, featuring separated offline ingestion and online query pipelines, a distributed 2-node Qdrant cluster (sharding + replication), Redis caching, hybrid dense+sparse retrieval with cross-encoder reranking, Prometheus + Grafana monitoring, Loki + Promtail centralized logging, Locust load testing, and automated Ragas-style quality evaluation.

![Architecture Diagram](docs/architecture.png)

## 1. Architecture Overview

| Component | Technology | Role & Scaling Strategy |
| :--- | :--- | :--- |
| **API Gateway / LB** | Nginx (`:8000`) | Reverse proxy, round-robin LB, rate/connection backpressure (`429`) |
| **Online Gateway** | FastAPI (`gateway`) | Orchestrates query pipeline, Redis response cache, stage timing, `1..4` replicas |
| **Embedding Service** | FastAPI + FastEmbed (`embedding`) | `BAAI/bge-small-en-v1.5` (384d) + `Qdrant/bm25` sparse + Redis cache, `1..4` replicas |
| **Retrieval Service** | FastAPI + Qdrant Client (`retrieval`) | Distributed Qdrant failover, Hybrid RRF + `ms-marco-MiniLM-L-6-v2` reranker, `1..4` replicas |
| **Generation Service** | FastAPI (`generation`) | Multi-provider LLM (Gemini / Groq / OpenAI / Simulated), bounded retries, abstention guard, `1..4` replicas |
| **Offline Ingestion** | FastAPI + PyMuPDF + RapidOCR (`ingestion`) | Isolated worker pool (`2` workers), OCR fallback for scanned PDFs, SHA-256 deduplication & versioning |
| **Vector Database** | Qdrant Cluster (`qdrant-node1`, `qdrant-node2`) | `shard_number=2`, `replication_factor=2`, `write_consistency_factor=1`, persistent volumes |
| **Cache** | Redis 7.4 | Embedding cache & query response cache |
| **Monitoring & Logs** | Prometheus + Grafana + Loki + Promtail | DNS SD scraping, 4 alert rules, CPU/RAM, tokens, USD cost, structured JSON logs (`:3000`, `:9090`, `:3100`) |

## 2. Quick Start & Deployment

### Prerequisites
- Docker Engine & Docker Compose v2+
- An LLM API key (`GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENAI_API_KEY`) in `.env`

### Configuration
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Set your `GEMINI_API_KEY` (or Groq/OpenAI key) inside `.env`. Never commit `.env` to git.

### Deploy Full Stack
```bash
docker compose up --build -d
```
On startup, the offline `ingestion` service automatically parses all PDFs in `data/raw/` (using PyMuPDF + RapidOCR for scanned documents), chunks them, generates dense + sparse vectors via `embedding`, and indexes them into the distributed Qdrant cluster without blocking online traffic.

### Live Service URLs
- **RAG API Gateway**: `http://localhost:8000` (Swagger docs: `http://localhost:8000/docs`)
- **Ingestion Service**: `http://localhost:8004/docs`
- **Grafana Dashboards & Logs**: `http://localhost:3000` (`admin` / `ragops_admin`)
- **Prometheus Metrics & Alerts**: `http://localhost:9090` (`http://localhost:9090/alerts`)
- **Loki API**: `http://localhost:3100`
- **Qdrant Dashboard**: `http://localhost:6333/dashboard`

## 3. Horizontal Scaling
Scale stateless online services independently (1, 2, or 4 replicas):
```bash
docker compose up -d --no-recreate --scale embedding=2 --scale retrieval=2 --scale generation=2 --scale gateway=2
```
Nginx (`api-gateway`), internal DNS failover (`shared/http_client.py`), and Prometheus `dns_sd_configs` automatically discover and load-balance across all replicas.

## 4. API Documentation

### `POST /query` (`http://localhost:8000/query`)
Request:
```json
{
  "query": "What risks are covered under the motor insurance policy?",
  "top_k": 5,
  "hybrid": true,
  "rerank": true,
  "use_cache": true,
  "simulate_llm": false
}
```
Response includes `request_id`, `answer`, `abstained`, `citations` (source file, page, section, score), `retrieved_chunks`, `timings_ms` (embedding, retrieval, generation, total), `tokens` (input/output), and `estimated_cost_usd`.

### `POST /ingest` (`http://localhost:8004/ingest`)
Triggers incremental directory ingestion with configurable `chunk_size`, `chunk_overlap`, `collection_name`, and `force_reindex`.

### `POST /ingest/upload` (`http://localhost:8004/ingest/upload`)
Uploads a single PDF for incremental ingestion; skips unchanged duplicates via SHA-256 hash and logs invalid files gracefully without crashing.

### `GET /health` & `GET /metrics`
Available on all services (`:8000`, `:8001`, `:8002`, `:8003`, `:8004`).

## 5. Dataset & Evaluation
- **Source Dataset**: 5 official UBL Insurers Policy Wordings PDFs in `data/raw/` (`Domestic-Air-Travel-Policy-Wording.pdf`, `Home-Insurance-Policy-Wording.pdf`, `Motor-Insurance-Policy-Wording.pdf`, `Personal-Accident-Insurance-Policy-Wording.pdf`, `Policy-Wording-ScheduleEx.-Countries.pdf`).
- **Evaluation Benchmark**: `eval/dataset.json` contains **50+ manually verified questions** across 6 categories (`simple_factual` >= 15, `complex_conditional` >= 10, `cross_document` >= 10, `exclusions_limitations` >= 5, `unanswerable` >= 5, `irrelevant` >= 5) with reference answers and source citations.

### Run Evaluation & Experiments
```bash
# Full Ragas-style automated evaluation
python eval/run_ragas_eval.py

# Parameter ablation experiments (chunk size, overlap, top-k, hybrid/rerank)
python eval/run_experiments.py
```

### Run Load Testing & Reliability Suite
```bash
# Automated 1, 2, 4 replica load test benchmarks (1, 10, 25, 50, 100 users)
python load_test/run_benchmarks.py

# Reliability & fault-tolerance suite (7 failure scenarios)
python tests/test_fault_tolerance.py

# Unit tests
pytest tests/test_unit.py -v
```

## 6. Creating & Pushing the GitHub Repository
A guide to help setup the repository for you to test.
```bash
git init
git add .
git status   # Verify .env is NOT listed (ignored via .gitignore)
git commit -m "Initial commit: Scalable RAGOps system for UBL Insurers Policy QA"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
