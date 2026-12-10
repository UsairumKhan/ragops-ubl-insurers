from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import fitz
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from qdrant_client import QdrantClient, models
from rapidocr_onnxruntime import RapidOCR

from shared.chunking import build_document_chunks, compute_sha256
from shared.http_client import post_with_failover
from shared.logging_utils import setup_logger
from shared.metrics import (
    INGESTION_CHUNKS_TOTAL,
    INGESTION_DOCS_TOTAL,
    QDRANT_VECTOR_COUNT,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    metrics_response,
    start_resource_sampler,
)
from shared.schemas import IngestFileResult, IngestRequest, IngestResponse

SERVICE_NAME = "ingestion"
logger = setup_logger(SERVICE_NAME)

QDRANT_NODES = [n.strip() for n in os.getenv("QDRANT_NODES", "http://qdrant-node1:6333,http://qdrant-node2:6333").split(",") if n.strip()]
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "insurance_policies")
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://embedding:8001")
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "51"))
INGESTION_WORKERS = int(os.getenv("INGESTION_WORKERS", "2"))
AUTO_INGEST = os.getenv("AUTO_INGEST_ON_STARTUP", "true").lower() == "true"
DATA_DIR = os.getenv("INGEST_DIR", "/data/raw")
# Render DPI for OCR fallback: higher DPI materially improves word-boundary
# detection on the scanned UBL PDFs (180 DPI produced run-together words).
OCR_DPI = int(os.getenv("OCR_DPI", "400"))
VECTOR_SIZE = 384

_executor = ThreadPoolExecutor(max_workers=INGESTION_WORKERS)
_ocr_engine: RapidOCR | None = None


def _get_ocr_engine() -> RapidOCR:
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


_ALPHA_RUN_RE = re.compile(r"[A-Za-z]+")
_WS_LOADED = False
# Abbreviations/proper nouns missing from wordsegment's dictionary (OCR headers).
_WS_EXTRA = {"ubl", "dha", "jami"}


def _deglue_ocr_text(text: str) -> str:
    """Repair run-together words produced by OCR on the scanned UBL policy PDFs.

    RapidOCR frequently drops inter-word spaces on these scans ("Whereastheinsured..."),
    which degrades both embedding and cross-encoder reranking quality. Every unknown
    alpha run (>= 4 chars) is segmented with wordsegment's statistical segmenter, but
    only when every resulting piece is a known word (plus single letters a/i and the
    project's abbreviation list), so genuine long words and OCR noise are never
    corrupted. wordsegment's unigram model keeps real compounds intact ("without",
    "therefore", "policyholder" all stay as-is).
    """
    global _WS_LOADED
    if not _WS_LOADED:
        from wordsegment import load as _ws_load

        _ws_load()
        _WS_LOADED = True
    from wordsegment import WORDS, segment

    # "loss,damage,cost" -> "loss, damage, cost" (punctuation-glued OCR lines)
    text = re.sub(r"(?<=[a-zA-Z]),(?=[a-zA-Z])", ", ", text)
    out: list[str] = []
    for tok in text.split():
        rebuilt: list[str] = []
        last = 0
        changed = False
        for m in _ALPHA_RUN_RE.finditer(tok):
            run = m.group(0)
            low = run.lower()
            if len(run) >= 4 and low not in WORDS and low not in _WS_EXTRA:
                try:
                    parts = segment(low)
                except Exception:
                    parts = []
                if (
                    len(parts) > 1
                    and sum(len(p) for p in parts) == len(run)
                    and all(p in WORDS or p in _WS_EXTRA or p in ("a", "i") for p in parts)
                ):
                    pieces: list[str] = []
                    for i, p in enumerate(parts):
                        if p in _WS_EXTRA:
                            pieces.append(p.upper())
                        elif i == 0 and run[0].isupper():
                            pieces.append(p.capitalize())
                        else:
                            pieces.append(p)
                    run = " ".join(pieces)
                    changed = True
            rebuilt.append(tok[last : m.start()])
            rebuilt.append(run)
            last = m.end()
        rebuilt.append(tok[last:])
        out.append("".join(rebuilt) if changed else tok)
    return " ".join(out)


def _get_qdrant_client() -> QdrantClient:
    last_err: Exception | None = None
    for url in QDRANT_NODES:
        try:
            c = QdrantClient(url=url, timeout=10.0)
            c.get_collections()
            return c
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"No reachable Qdrant node: {last_err}")


def ensure_collection(client: QdrantClient, collection_name: str) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        return
    params = dict(
        collection_name=collection_name,
        vectors_config={"dense": models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    try:
        client.create_collection(shard_number=2, replication_factor=2, write_consistency_factor=1, **params)
    except Exception as exc:
        # Concurrent ingestion workers may create the collection between our existence
        # check and this call -> HTTP 409 "already exists" is success, not failure.
        still_missing = collection_name not in {c.name for c in client.get_collections().collections}
        if not still_missing:
            logger.info(
                f"Collection {collection_name} created concurrently by another worker",
                extra={"event": "collection_created_concurrently"},
            )
            return
        try:
            # Fallback for single-node Qdrant running without cluster support
            client.create_collection(**params)
        except Exception as exc2:
            still_missing = collection_name not in {c.name for c in client.get_collections().collections}
            if not still_missing:
                return
            raise RuntimeError(f"Failed to create collection {collection_name}: {exc2}") from exc2
    client.create_payload_index(collection_name, "document_id", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(collection_name, "doc_hash", models.PayloadSchemaType.KEYWORD)


def _wait_collection_ready(client: QdrantClient, collection_name: str, timeout_s: float = 60.0) -> None:
    """A freshly created collection's shard replicas need to become active on every peer
    before it accepts writes; otherwise upserts fail with 'not enough active replicas'."""
    deadline = time.time() + timeout_s
    last: object = None
    while time.time() < deadline:
        try:
            info = client.get_collection(collection_name)
            status = str(info.status).lower()
            if status.endswith("green"):
                return
            last = status
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(1.0)
    logger.warning(
        f"Collection {collection_name} not green after {timeout_s}s (last={last}); proceeding",
        extra={"event": "collection_ready_timeout"},
    )


def _extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(doc, start=1):
        txt = (page.get_text("text") or "").strip()
        if len(txt) < 40:
            # Fallback to OCR for scanned image pages
            pix = page.get_pixmap(dpi=OCR_DPI)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                img = img[:, :, :3]
            ocr_res, _ = _get_ocr_engine()(img)
            if ocr_res:
                txt = _deglue_ocr_text("\n".join(line[1] for line in ocr_res if len(line) >= 2).strip())
        if txt:
            pages.append((idx, txt))
    doc.close()
    if not pages:
        raise ValueError("PDF contains no extractable text even after OCR")
    return pages


def _check_existing_doc(client: QdrantClient, collection: str, document_id: str) -> tuple[str | None, int]:
    pts, _ = client.scroll(
        collection_name=collection,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
        ),
        limit=1,
        with_payload=True,
    )
    if not pts:
        return None, 0
    pl = pts[0].payload or {}
    return pl.get("doc_hash"), int(pl.get("doc_version", 1))


async def _ingest_bytes(
    file_name: str,
    file_bytes: bytes,
    collection: str,
    chunk_size: int,
    chunk_overlap: int,
    force_reindex: bool,
    request_id: str,
) -> IngestFileResult:
    document_id = Path(file_name).stem
    try:
        doc_hash = compute_sha256(file_bytes)
        client = await asyncio.to_thread(_get_qdrant_client)
        await asyncio.to_thread(ensure_collection, client, collection)

        existing_hash, existing_ver = await asyncio.to_thread(_check_existing_doc, client, collection, document_id)
        if existing_hash == doc_hash and not force_reindex:
            INGESTION_DOCS_TOTAL.labels(status="skipped_duplicate").inc()
            logger.info(
                f"Skipping duplicate document {file_name}",
                extra={"request_id": request_id, "event": "ingest_skip_duplicate", "extra_data": {"document_id": document_id}},
            )
            return IngestFileResult(
                file_name=file_name,
                document_id=document_id,
                status="skipped_duplicate",
                chunks_indexed=0,
                doc_version=existing_ver,
            )

        next_version = existing_ver + 1 if existing_hash else 1
        pages = await asyncio.get_running_loop().run_in_executor(_executor, _extract_pdf_pages, file_bytes)
        chunks = build_document_chunks(
            pages=pages,
            document_id=document_id,
            source_file=file_name,
            doc_hash=doc_hash,
            doc_version=next_version,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError("No chunks produced from document")

        if existing_hash is not None:
            await asyncio.to_thread(
                client.delete,
                collection_name=collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
                    )
                ),
            )

        batch_size = 32
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            resp = await post_with_failover(
                EMBEDDING_URL,
                "/embed",
                {"texts": [c.text for c in batch], "include_sparse": True, "is_query": False},
                timeout=30.0,
                headers={"X-Request-ID": request_id},
            )
            resp.raise_for_status()
            emb_data = resp.json()

            points = []
            for j, chunk in enumerate(batch):
                s_vec = emb_data["sparse_vectors"][j]
                points.append(
                    models.PointStruct(
                        id=chunk.chunk_id,
                        vector={
                            "dense": emb_data["dense_vectors"][j],
                            "sparse": models.SparseVector(indices=s_vec["indices"], values=s_vec["values"]),
                        },
                        payload={
                            "chunk_id": chunk.chunk_id,
                            "document_id": chunk.document_id,
                            "source_file": chunk.source_file,
                            "page": chunk.page,
                            "section": chunk.section,
                            "text": chunk.text,
                            "doc_hash": chunk.doc_hash,
                            "doc_version": chunk.doc_version,
                        },
                    )
                )
            for attempt in range(1, 5):
                try:
                    await asyncio.to_thread(client.upsert, collection_name=collection, points=points, wait=True)
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 4:
                        raise
                    logger.warning(
                        f"Transient upsert failure for {file_name} batch {i // batch_size} (attempt {attempt}): {exc}",
                        extra={"request_id": request_id, "event": "upsert_retry", "error": str(exc)},
                    )
                    await asyncio.sleep(2.0 * attempt)

        status = "updated_version" if existing_hash else "indexed"
        INGESTION_DOCS_TOTAL.labels(status=status).inc()
        INGESTION_CHUNKS_TOTAL.labels(status="indexed").inc(len(chunks))

        info = await asyncio.to_thread(client.get_collection, collection)
        if info.points_count is not None:
            QDRANT_VECTOR_COUNT.labels(collection=collection).set(info.points_count)

        logger.info(
            f"Indexed {file_name} ({len(chunks)} chunks, v{next_version})",
            extra={
                "request_id": request_id,
                "event": "ingest_doc_success",
                "extra_data": {"document_id": document_id, "chunks": len(chunks), "version": next_version},
            },
        )
        return IngestFileResult(
            file_name=file_name,
            document_id=document_id,
            status=status,
            chunks_indexed=len(chunks),
            doc_version=next_version,
        )
    except Exception as exc:
        INGESTION_DOCS_TOTAL.labels(status="failed").inc()
        logger.error(
            f"Failed to ingest {file_name}: {exc}",
            extra={"request_id": request_id, "event": "ingest_doc_failed", "error": str(exc)},
        )
        return IngestFileResult(
            file_name=file_name,
            document_id=document_id,
            status="failed",
            chunks_indexed=0,
            error=str(exc),
        )


async def _startup_auto_ingest() -> None:
    await asyncio.sleep(8)
    data_path = Path(DATA_DIR)
    if not data_path.is_dir():
        return
    for attempt in range(10):
        try:
            req = IngestRequest(
                directory=DATA_DIR,
                chunk_size=DEFAULT_CHUNK_SIZE,
                chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                collection_name=DEFAULT_COLLECTION,
            )
            await run_ingest(req)
            return
        except Exception as exc:
            logger.warning(f"Startup auto-ingest retry {attempt + 1}: {exc}", extra={"event": "auto_ingest_retry"})
            await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(_: FastAPI):
    start_resource_sampler(SERVICE_NAME)
    if AUTO_INGEST:
        asyncio.create_task(_startup_auto_ingest())
    logger.info("Ingestion service ready", extra={"event": "ready"})
    yield


app = FastAPI(title="RAGOps Ingestion Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "workers": INGESTION_WORKERS,
        "replica": os.getenv("HOSTNAME", "local"),
    }


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.post("/ingest", response_model=IngestResponse)
async def run_ingest(req: IngestRequest) -> IngestResponse:
    t0 = time.perf_counter()
    request_id = str(uuid.uuid4())
    target_dir = Path(req.directory)
    if not target_dir.is_dir():
        REQUEST_COUNT.labels(SERVICE_NAME, "/ingest", "400").inc()
        raise HTTPException(status_code=400, detail=f"Directory not found: {req.directory}")

    files = sorted(p for p in target_dir.iterdir() if p.is_file())
    collection = req.collection_name or DEFAULT_COLLECTION
    sem = asyncio.Semaphore(INGESTION_WORKERS)

    # Create the collection once, before the workers start, and wait until its shard
    # replicas are active on every peer. Concurrent first-writes to a brand-new
    # distributed collection otherwise fail with 500 "not enough active replicas".
    client = await asyncio.to_thread(_get_qdrant_client)
    await asyncio.to_thread(ensure_collection, client, collection)
    await asyncio.to_thread(_wait_collection_ready, client, collection)

    async def _worker(file_path: Path) -> IngestFileResult:
        async with sem:
            if file_path.suffix.lower() != ".pdf":
                INGESTION_DOCS_TOTAL.labels(status="failed").inc()
                logger.error(
                    f"Unsupported file format: {file_path.name}",
                    extra={"request_id": request_id, "event": "ingest_invalid_file", "error": "Not a PDF"},
                )
                return IngestFileResult(
                    file_name=file_path.name,
                    document_id=file_path.stem,
                    status="failed",
                    error="Unsupported file type (expected .pdf)",
                )
            data = await asyncio.to_thread(file_path.read_bytes)
            return await _ingest_bytes(
                file_name=file_path.name,
                file_bytes=data,
                collection=collection,
                chunk_size=req.chunk_size,
                chunk_overlap=req.chunk_overlap,
                force_reindex=req.force_reindex,
                request_id=request_id,
            )

    results = await asyncio.gather(*(_worker(p) for p in files))
    duration_s = time.perf_counter() - t0
    REQUEST_COUNT.labels(SERVICE_NAME, "/ingest", "200").inc()
    REQUEST_LATENCY.labels(SERVICE_NAME, "/ingest").observe(duration_s)

    indexed = sum(1 for r in results if r.status in ("indexed", "updated_version"))
    skipped = sum(1 for r in results if r.status == "skipped_duplicate")
    failed = sum(1 for r in results if r.status == "failed")
    chunks_total = sum(r.chunks_indexed for r in results)

    return IngestResponse(
        request_id=request_id,
        total_files=len(results),
        indexed_files=indexed,
        skipped_files=skipped,
        failed_files=failed,
        total_chunks_indexed=chunks_total,
        duration_ms=round(duration_s * 1000, 2),
        results=results,
    )


@app.post("/ingest/upload", response_model=IngestFileResult)
async def ingest_upload(
    file: UploadFile = File(...),
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_reindex: bool = False,
) -> IngestFileResult:
    t0 = time.perf_counter()
    request_id = str(uuid.uuid4())
    content = await file.read()
    filename = file.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        INGESTION_DOCS_TOTAL.labels(status="failed").inc()
        logger.error(
            f"Invalid upload file type: {filename}",
            extra={"request_id": request_id, "event": "upload_invalid", "error": "Only PDF files are supported"},
        )
        res = IngestFileResult(
            file_name=filename,
            document_id=Path(filename).stem,
            status="failed",
            error="Only PDF files are supported",
        )
    else:
        res = await _ingest_bytes(
            file_name=filename,
            file_bytes=content,
            collection=DEFAULT_COLLECTION,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_reindex=force_reindex,
            request_id=request_id,
        )
    REQUEST_COUNT.labels(SERVICE_NAME, "/ingest/upload", "200").inc()
    REQUEST_LATENCY.labels(SERVICE_NAME, "/ingest/upload").observe(time.perf_counter() - t0)
    return res
