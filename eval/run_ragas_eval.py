from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", os.getenv("LLM_MODEL", "gemini-2.5-flash"))

JUDGE_PROMPT = """You are an objective RAG evaluation judge following the Ragas methodology.
Evaluate the RAG system output on a 0.0 to 1.0 scale for each metric:

Question: {question}
Category: {category}
Reference Answer: {reference_answer}
Retrieved Context:
{context}

Generated Answer: {answer}
System Abstained: {abstained}

Score definitions (return strict JSON only):
- faithfulness: Fraction of factual claims in Generated Answer supported by Retrieved Context (1.0 if abstained appropriately when context is insufficient).
- answer_relevancy: How directly and completely Generated Answer addresses the Question.
- context_precision: Whether relevant chunks rank near the top of Retrieved Context (0.0 if irrelevant/unanswerable and no relevant chunks exist, or score ranking quality 0.0-1.0).
- context_recall: Extent to which Retrieved Context contains the evidence needed for Reference Answer.
- answer_correctness: Factual accuracy and completeness of Generated Answer compared to Reference Answer.

Return ONLY valid JSON with keys:
{{"faithfulness": float, "answer_relevancy": float, "context_precision": float, "context_recall": float, "answer_correctness": float, "reason": str}}
"""


SCORE_KEYS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")


def _parse_scores(raw: object) -> dict | None:
    """The judge occasionally wraps its JSON in a list; normalise and validate it."""
    if isinstance(raw, list):
        raw = next((x for x in raw if isinstance(x, dict)), None)
    if not isinstance(raw, dict) or not all(k in raw for k in SCORE_KEYS):
        return None
    try:
        out = {k: float(raw[k]) for k in SCORE_KEYS}
    except (TypeError, ValueError):
        return None
    out["reason"] = str(raw.get("reason", ""))[:500]
    return out


def judge_with_gemini(client: httpx.Client, item: dict, rag_resp: dict) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set for automated evaluation judge")

    ctx_str = "\n\n".join(
        f"[{i+1}] ({c['source_file']} p.{c['page']}, score={c['score']:.3f}): {c['text'][:600]}"
        for i, c in enumerate(rag_resp.get("retrieved_chunks", []))
    ) or "(No chunks retrieved)"

    prompt = JUDGE_PROMPT.format(
        question=item["question"],
        category=item["category"],
        reference_answer=item["reference_answer"],
        context=ctx_str,
        answer=rag_resp["answer"],
        abstained=rag_resp["abstained"],
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{JUDGE_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    for attempt in range(6):
        try:
            resp = client.post(url, json=payload, timeout=30.0)
        except httpx.TransportError:
            time.sleep(min(2.0 * (2**attempt), 20.0))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(2.0 * (2**attempt), 30.0))
            continue
        resp.raise_for_status()
        try:
            txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = _parse_scores(json.loads(txt))
            if parsed is not None:
                return parsed
        except (KeyError, IndexError, json.JSONDecodeError):
            pass
        time.sleep(2.0 + attempt)
        continue
    raise RuntimeError("Gemini judge failed after retries")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated Ragas-style RAG evaluation")
    parser.add_argument("--dataset", default="eval/dataset.json")
    parser.add_argument("--out", default="eval/results/ragas_eval_results.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--limit", type=int, default=0, help="0 means evaluate all questions")
    parser.add_argument("--sleep", type=float, default=0.5, help="Delay between calls for API rate limit")
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit > 0:
        dataset = dataset[: args.limit]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    rows = []
    done_ids: set[str] = set()
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            rows = [r for r in prev.get("rows", []) if r.get("id")]
            done_ids = {r["id"] for r in rows}
            if done_ids:
                print(f"Resuming: {len(done_ids)} questions already evaluated")
        except Exception:
            rows, done_ids = [], set()

    with httpx.Client(
        timeout=45.0,
        transport=httpx.HTTPTransport(local_address="0.0.0.0", retries=2),
    ) as client:
        for idx, item in enumerate(dataset, start=1):
            if item["id"] in done_ids:
                continue
            t0 = time.perf_counter()
            r = client.post(
                f"{GATEWAY_URL}/query",
                json={
                    "query": item["question"],
                    "top_k": args.top_k,
                    "hybrid": args.hybrid,
                    "rerank": args.rerank,
                    "use_cache": False,
                    "simulate_llm": False,
                    "collection_name": args.collection,
                },
            )
            r.raise_for_status()
            rag_resp = r.json()
            latency_s = round(time.perf_counter() - t0, 3)

            is_abstention_case = item["category"] in ("unanswerable", "irrelevant")
            abstention_correct = (rag_resp["abstained"] is True) if is_abstention_case else (rag_resp["abstained"] is False)

            scores = judge_with_gemini(client, item, rag_resp)
            row = {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "abstained": rag_resp["abstained"],
                "expected_abstain": is_abstention_case,
                "abstention_correct": abstention_correct,
                "latency_s": latency_s,
                "timings_ms": rag_resp["timings_ms"],
                "tokens": rag_resp["tokens"],
                "cost_usd": rag_resp["estimated_cost_usd"],
                "faithfulness": float(scores["faithfulness"]),
                "answer_relevancy": float(scores["answer_relevancy"]),
                "context_precision": float(scores["context_precision"]),
                "context_recall": float(scores["context_recall"]),
                "answer_correctness": float(scores["answer_correctness"]),
                "answer_preview": rag_resp["answer"][:200],
            }
            rows.append(row)
            print(
                f"[{idx}/{len(dataset)}] {item['category']:22s} | lat={latency_s:.2f}s | "
                f"faith={row['faithfulness']:.2f} rel={row['answer_relevancy']:.2f} "
                f"corr={row['answer_correctness']:.2f} abst_ok={abstention_correct}"
            )
            out_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
            if args.sleep > 0:
                time.sleep(args.sleep)

    order = {item["id"]: i for i, item in enumerate(dataset)}
    rows.sort(key=lambda r: order.get(r["id"], 10**6))

    answerable = [x for x in rows if x["category"] not in ("unanswerable", "irrelevant")]
    unanswerable = [x for x in rows if x["category"] == "unanswerable"]
    irrelevant = [x for x in rows if x["category"] == "irrelevant"]

    summary = {
        "total_questions": len(rows),
        "answerable_count": len(answerable),
        "avg_faithfulness": round(statistics.mean(x["faithfulness"] for x in answerable), 4) if answerable else 0.0,
        "avg_answer_relevancy": round(statistics.mean(x["answer_relevancy"] for x in answerable), 4) if answerable else 0.0,
        "avg_context_precision": round(statistics.mean(x["context_precision"] for x in answerable), 4) if answerable else 0.0,
        "avg_context_recall": round(statistics.mean(x["context_recall"] for x in answerable), 4) if answerable else 0.0,
        "avg_answer_correctness": round(statistics.mean(x["answer_correctness"] for x in answerable), 4) if answerable else 0.0,
        "unanswerable_abstention_accuracy": round(
            sum(1 for x in unanswerable if x["abstention_correct"]) / max(1, len(unanswerable)), 4
        ),
        "irrelevant_abstention_accuracy": round(
            sum(1 for x in irrelevant if x["abstention_correct"]) / max(1, len(irrelevant)), 4
        ),
        "overall_abstention_accuracy": round(
            sum(1 for x in (unanswerable + irrelevant) if x["abstention_correct"]) / max(1, len(unanswerable) + len(irrelevant)), 4
        ),
        "avg_latency_s": round(statistics.mean(x["latency_s"] for x in rows), 3),
        "p95_latency_s": round(sorted(x["latency_s"] for x in rows)[int(0.95 * (len(rows) - 1))], 3),
        "total_cost_usd": round(sum(x["cost_usd"] for x in rows), 6),
    }

    output = {"summary": summary, "rows": rows}
    Path(args.out).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
