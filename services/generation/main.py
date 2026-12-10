from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException

from shared.logging_utils import setup_logger
from shared.metrics import (
    ABSTENTIONS_TOTAL,
    LLM_COST_USD_TOTAL,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    STAGE_LATENCY,
    TOKENS_TOTAL,
    metrics_response,
    start_resource_sampler,
)
from shared.schemas import ChunkPayload, Citation, GenerateRequest, GenerateResponse

SERVICE_NAME = "generation"
logger = setup_logger(SERVICE_NAME)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
LLM_FALLBACK_MODELS = [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "gemini-2.0-flash").split(",") if m.strip()]
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
INPUT_COST_PER_1M = float(os.getenv("LLM_INPUT_COST_PER_1M", "0.15"))
OUTPUT_COST_PER_1M = float(os.getenv("LLM_OUTPUT_COST_PER_1M", "0.60"))

ABSTENTION_TEXT = (
    "I cannot answer this question based on the available UBL Insurers policy documents. "
    "The retrieved policy wording does not contain sufficient relevant information."
)

SYSTEM_PROMPT = (
    "You are a precise UBL Insurers policy assistant. Answer ONLY using the provided policy context excerpts.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using [Source: <source_file>, Page <page>].\n"
    "2. Do not invent policy terms, limits, exclusions, or external facts.\n"
    "3. If the provided context does not contain sufficient information to answer the question, "
    "respond with exactly: INSUFFICIENT_INFORMATION: followed by a brief explanation of what is missing."
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    start_resource_sampler(SERVICE_NAME)
    logger.info("Generation service ready", extra={"event": "ready"})
    yield


app = FastAPI(title="RAGOps Generation Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "provider": LLM_PROVIDER,
        "model": LLM_MODEL,
        "replica": os.getenv("HOSTNAME", "local"),
    }


@app.get("/metrics")
def metrics():
    return metrics_response()


def _build_prompt(query: str, chunks: list[ChunkPayload]) -> str:
    ctx_blocks = []
    for idx, c in enumerate(chunks, start=1):
        ctx_blocks.append(
            f"[{idx}] Document: {c.source_file} | Page: {c.page} | Section: {c.section} | Score: {c.score:.3f}\n{c.text}"
        )
    context_str = "\n\n---\n\n".join(ctx_blocks)
    return f"Policy Context:\n{context_str}\n\nQuestion: {query}\n\nAnswer:"


def _estimate_cost(in_tok: int, out_tok: int) -> float:
    return round((in_tok / 1_000_000) * INPUT_COST_PER_1M + (out_tok / 1_000_000) * OUTPUT_COST_PER_1M, 8)


async def _call_gemini(model: str, prompt: str) -> tuple[str, int, int]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 650},
    }
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT_SECONDS) as client:
        resp = await client.post(url, json=payload)
        if resp.status_code in (429, 500, 502, 503, 504):
            raise httpx.HTTPStatusError(f"Transient Gemini HTTP {resp.status_code}", request=resp.request, response=resp)
        resp.raise_for_status()
        data = resp.json()
    candidates = data.get("candidates") or []
    text = ""
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
    usage = data.get("usageMetadata", {})
    in_tok = int(usage.get("promptTokenCount", max(1, len(prompt) // 4)))
    out_tok = int(usage.get("candidatesTokenCount", max(1, len(text) // 4)))
    return text, in_tok, out_tok


async def _call_openai_compat(url: str, api_key: str, model: str, prompt: str) -> tuple[str, int, int]:
    if not api_key:
        raise RuntimeError("API key is not configured for OpenAI-compatible provider")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 650,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT_SECONDS) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code in (429, 500, 502, 503, 504):
            raise httpx.HTTPStatusError(f"Transient LLM HTTP {resp.status_code}", request=resp.request, response=resp)
        resp.raise_for_status()
        data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    in_tok = int(usage.get("prompt_tokens", max(1, len(prompt) // 4)))
    out_tok = int(usage.get("completion_tokens", max(1, len(text) // 4)))
    return text, in_tok, out_tok


async def _invoke_llm_with_retries(prompt: str, model_override: str | None) -> tuple[str, int, int, str]:
    models_to_try = [model_override or LLM_MODEL] + [m for m in LLM_FALLBACK_MODELS if m != (model_override or LLM_MODEL)]
    last_err: Exception | None = None

    for model_name in models_to_try:
        for attempt in range(LLM_MAX_RETRIES):
            try:
                if LLM_PROVIDER == "gemini":
                    text, in_tok, out_tok = await _call_gemini(model_name, prompt)
                elif LLM_PROVIDER == "groq":
                    text, in_tok, out_tok = await _call_openai_compat(
                        "https://api.groq.com/openai/v1/chat/completions",
                        os.getenv("GROQ_API_KEY", "").strip(),
                        model_name,
                        prompt,
                    )
                elif LLM_PROVIDER == "openai":
                    text, in_tok, out_tok = await _call_openai_compat(
                        "https://api.openai.com/v1/chat/completions",
                        os.getenv("OPENAI_API_KEY", "").strip(),
                        model_name,
                        prompt,
                    )
                else:
                    raise RuntimeError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")
                return text, in_tok, out_tok, model_name
            except Exception as exc:
                last_err = exc
                logger.warning(
                    f"LLM call failed (model={model_name}, attempt={attempt + 1}): {type(exc).__name__}",
                    extra={"event": "llm_retry", "error": str(exc)},
                )
                if attempt < LLM_MAX_RETRIES - 1:
                    await asyncio.sleep(min(0.5 * (2**attempt), 4.0))

    raise RuntimeError(f"All LLM retries failed: {last_err}")


@app.post("/generate", response_model=GenerateResponse)
async def generate(
    req: GenerateRequest,
    x_request_id: str = Header(default="no-req-id"),
) -> GenerateResponse:
    t0 = time.perf_counter()
    top_score = max((c.score for c in req.chunks), default=0.0)

    if not req.chunks or top_score < req.abstention_threshold:
        elapsed_s = time.perf_counter() - t0
        ABSTENTIONS_TOTAL.labels(reason="low_retrieval_score").inc()
        REQUEST_COUNT.labels(SERVICE_NAME, "/generate", "200").inc()
        REQUEST_LATENCY.labels(SERVICE_NAME, "/generate").observe(elapsed_s)
        STAGE_LATENCY.labels(SERVICE_NAME, "generation").observe(elapsed_s)
        return GenerateResponse(
            answer=ABSTENTION_TEXT,
            abstained=True,
            citations=[],
            model="abstention-guard",
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            processing_ms=round(elapsed_s * 1000, 2),
        )

    citations = [
        Citation(
            document_id=c.document_id,
            source_file=c.source_file,
            page=c.page,
            section=c.section,
            score=c.score,
        )
        for c in req.chunks[:3]
    ]

    if req.simulate_llm or LLM_PROVIDER == "simulated":
        await asyncio.sleep(0.08)
        top = req.chunks[0]
        answer = (
            f"[Simulated LLM] Based on {top.source_file} (Page {top.page}, {top.section}): "
            f"{top.text[:320]} [Source: {top.source_file}, Page {top.page}]"
        )
        in_tok = max(10, sum(len(c.text) for c in req.chunks) // 4)
        out_tok = max(10, len(answer) // 4)
        used_model = "simulated-llm"
        abstained = False
    else:
        prompt = _build_prompt(req.query, req.chunks)
        try:
            raw_text, in_tok, out_tok, used_model = await _invoke_llm_with_retries(prompt, req.model_override)
        except Exception as exc:
            elapsed_s = time.perf_counter() - t0
            REQUEST_COUNT.labels(SERVICE_NAME, "/generate", "503").inc()
            REQUEST_LATENCY.labels(SERVICE_NAME, "/generate").observe(elapsed_s)
            logger.error(
                "LLM generation failed after bounded retries",
                extra={"request_id": x_request_id, "event": "llm_unavailable", "error": str(exc)},
            )
            raise HTTPException(
                status_code=503,
                detail="LLM generation provider is currently unavailable after bounded retries.",
            )

        if raw_text.upper().startswith("INSUFFICIENT_INFORMATION"):
            abstained = True
            answer = ABSTENTION_TEXT
            citations = []
            ABSTENTIONS_TOTAL.labels(reason="llm_insufficient_context").inc()
        else:
            abstained = False
            answer = raw_text

    cost_usd = _estimate_cost(in_tok, out_tok)
    TOKENS_TOTAL.labels(SERVICE_NAME, used_model, "input").inc(in_tok)
    TOKENS_TOTAL.labels(SERVICE_NAME, used_model, "output").inc(out_tok)
    LLM_COST_USD_TOTAL.labels(SERVICE_NAME, used_model).inc(cost_usd)

    elapsed_s = time.perf_counter() - t0
    elapsed_ms = round(elapsed_s * 1000, 2)
    REQUEST_COUNT.labels(SERVICE_NAME, "/generate", "200").inc()
    REQUEST_LATENCY.labels(SERVICE_NAME, "/generate").observe(elapsed_s)
    STAGE_LATENCY.labels(SERVICE_NAME, "generation").observe(elapsed_s)

    logger.info(
        "Generated response",
        extra={
            "request_id": x_request_id,
            "duration_ms": elapsed_ms,
            "event": "generate_success",
            "replica": os.getenv("HOSTNAME", "local"),
            "extra_data": {
                "model": used_model,
                "abstained": abstained,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": cost_usd,
            },
        },
    )

    return GenerateResponse(
        answer=answer,
        abstained=abstained,
        citations=citations,
        model=used_model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=cost_usd,
        processing_ms=elapsed_ms,
    )
