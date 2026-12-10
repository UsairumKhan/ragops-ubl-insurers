from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _table(data: list[list[str]], col_widths=None) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def main() -> None:
    out_pdf = Path("docs/RAGOps_Technical_Report_and_Viva_Guide.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#1e3a8a"), spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0f172a"), spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=5)
    code = ParagraphStyle("Code", parent=styles["Code"], fontSize=8, backColor=colors.HexColor("#f1f5f9"), leftIndent=8, rightIndent=8)

    story = []
    story.append(Paragraph("MLOps Assignment 03: Scalable RAG System with RAGOps", h1))
    story.append(Paragraph("Technical Report, Experimental Findings & Viva Preparation Guide", h2))
    story.append(Spacer(1, 6))

    # 1. System Overview & Architecture
    story.append(Paragraph("1. System Architecture & Engineering Design", h1))
    story.append(
        Paragraph(
            "We designed and deployed a production-oriented Retrieval-Augmented Generation (RAG) system for UBL Insurers "
            "policy wordings (Domestic Air Travel, International Travel, Home Insurance, Motor Insurance, and 24/7 Muhafiz "
            "Personal Accident). The architecture strictly decouples the offline ingestion pipeline from the online query "
            "pipeline while sharing a distributed 2-node Qdrant vector cluster and identical text normalization + embedding "
            "models (BAAI/bge-small-en-v1.5 dense + Qdrant/bm25 sparse).",
            body,
        )
    )

    arch_img = Path("docs/architecture.png")
    if arch_img.exists():
        story.append(Image(str(arch_img), width=6.9 * inch, height=3.9 * inch))
        story.append(Spacer(1, 6))

    story.append(
        _table(
            [
                ["Service", "Tech / Model", "Scaling & Reliability Mechanism"],
                ["api-gateway", "Nginx 1.27", "Round-robin LB via Docker DNS, 120 RPS / 150 conn backpressure (429), upstream retry"],
                ["gateway", "FastAPI (:8000)", "Stateless orchestrator, Redis query cache, stage timing, 1-4 replicas"],
                ["embedding", "FastEmbed (:8001)", "BGE-small-en-v1.5 (384d) + BM25 sparse + Redis embedding cache, 1-4 replicas"],
                ["retrieval", "FastAPI (:8002)", "Qdrant cluster failover, Hybrid RRF + CrossEncoder reranker (MiniLM-L-6-v2), 1-4 replicas"],
                ["generation", "FastAPI (:8003)", "Gemini 2.5 Flash (+ fallback/Groq/OpenAI/Simulated), bounded retries, abstention guard"],
                ["ingestion", "PyMuPDF + RapidOCR", "Isolated offline worker pool (2 workers), auto OCR for scanned PDFs, SHA-256 versioning"],
                ["qdrant-node1/2", "Qdrant v1.12.6", "2-node P2P cluster: shard_number=2, replication_factor=2, write_consistency=1"],
                ["Observability", "Prom + Grafana + Loki", "DNS SD scraping, 4 alert rules, psutil CPU/RAM, tokens, USD cost, JSON logs via Promtail"],
            ],
            col_widths=[1.1 * inch, 1.4 * inch, 4.4 * inch],
        )
    )

    # 2. Key Engineering Challenges Solved
    story.append(Paragraph("2. Key Engineering Challenges & Decisions", h1))
    challenges = [
        "<b>Scanned PDF Discovery (Critical Fix):</b> Inspecting the 5 official UBL PDFs revealed that Home (14 pages), Motor (3 pages), and Personal Accident (3 pages) are scanned image PDFs with 0 selectable text chars. We added automatic RapidOCR fallback in the ingestion service whenever a page yields &lt;40 characters, ensuring 100% corpus coverage.",
        "<b>OCR Run-Together Word Repair (Measured Fix):</b> After indexing, average token length exposed broken OCR spacing on scanned pages (Motor: 26.7 chars/token vs 6.1 for native PDFs), which poisoned both dense retrieval and cross-encoder reranking and caused universal abstention. We added a conservative wordsegment de-gluing step to the OCR path that only splits unknown runs when every resulting piece is a known word (legitimate words like 'without', 'therefore' and 'policyholder' are preserved). Average token length is now 6.1-6.5 for every document and the Motor Section-1 rerank score rose from 0.68 to 0.90.",
        "<b>Replica Discovery & Failover:</b> Standard HTTP connection pools cache a single Docker DNS IP. We implemented dynamic DNS A-record resolution with randomized round-robin and bounded retries (shared/http_client.py) plus Nginx resolver valid=2s, enabling instant failover when an embedding or retrieval replica is killed.",
        "<b>Distributed Qdrant High Availability:</b> Configuring shard_number=2 and replication_factor=2 across qdrant-node1 and qdrant-node2 ensures all shards remain readable if one node fails.",
        "<b>Grounded Abstention Guard:</b> Combining Cross-Encoder sigmoid calibration with a data-driven threshold (0.42, selected from a sweep over all 56 evaluation questions: median top-1 score was 0.575 for answerable questions vs 0.043 for unanswerable and 0.000 for irrelevant) and a strict LLM prompt instruction ('INSUFFICIENT_INFORMATION:') prevents hallucinations without wasting LLM tokens on irrelevant matches.",
        "<b>Cost-Effective Caching & Observability:</b> Redis caches both embeddings and normalized query responses; structured JSON logs redact API keys/tokens automatically and feed Promtail -> Loki -> Grafana.",
    ]
    for c in challenges:
        story.append(Paragraph(f"• {c}", body))

    # 3. RAG Quality Evaluation
    story.append(PageBreak())
    story.append(Paragraph("3. Automated RAG Quality Evaluation (50+ Questions)", h1))
    eval_file = Path("eval/results/ragas_eval_results.json")
    if eval_file.exists():
        ev = json.loads(eval_file.read_text(encoding="utf-8"))
        s = ev["summary"]
        answered = sum(
            1 for r in ev["rows"] if r["category"] not in ("unanswerable", "irrelevant") and not r["abstained"]
        )
        answerable_total = sum(1 for r in ev["rows"] if r["category"] not in ("unanswerable", "irrelevant"))
        story.append(
            _table(
                [
                    ["Metric", "Measured Value", "Notes"],
                    ["Total Questions Evaluated", str(s["total_questions"]), "19 Simple, 11 Complex, 10 Cross-Doc, 6 Excl, 5 Unans, 5 Irrel"],
                    ["Answerable Questions Answered", f"{answered}/{answerable_total}", "Remaining abstained by the calibrated 0.42 guard (recall-limited queries)"],
                    ["Faithfulness", f"{s['avg_faithfulness']:.3f}", "Claims supported by retrieved context"],
                    ["Answer Relevancy", f"{s['avg_answer_relevancy']:.3f}", "Directness and completeness to question"],
                    ["Context Precision", f"{s['avg_context_precision']:.3f}", "Relevant chunk ranking quality"],
                    ["Context Recall", f"{s['avg_context_recall']:.3f}", "Reference evidence coverage in top-k"],
                    ["Answer Correctness", f"{s['avg_answer_correctness']:.3f}", "Accuracy vs manually verified reference"],
                    ["Unanswerable Abstention Acc.", f"{s['unanswerable_abstention_accuracy']*100:.1f}%", "Separate evaluation on unanswerable queries"],
                    ["Irrelevant Abstention Acc.", f"{s['irrelevant_abstention_accuracy']*100:.1f}%", "Separate evaluation on out-of-domain queries"],
                    ["Avg / P95 End-to-End Latency", f"{s['avg_latency_s']}s / {s['p95_latency_s']}s", "Real Gemini 2.5 Flash end-to-end"],
                    ["Total Eval LLM Cost", f"${s['total_cost_usd']:.5f}", "Estimated from input/output token counts"],
                ],
                col_widths=[2.1 * inch, 1.3 * inch, 3.5 * inch],
            )
        )
    else:
        story.append(Paragraph("Evaluation results file not found yet; run eval/run_ragas_eval.py after deployment.", body))

    story.append(Paragraph("3.1 Experimental Parameter Sweep (Chunking, Overlap, Top-K, Hybrid/Rerank)", h2))
    exp_file = Path("eval/results/experiments/experiment_comparison.json")
    if exp_file.exists():
        exps = json.loads(exp_file.read_text(encoding="utf-8"))
        story.append(
            Paragraph(
                "Every configuration indexed the identical five-document corpus (fresh collection, verified complete) and "
                "was scored with the same Gemini judge prompt on the first 20 answerable questions (15 simple factual, "
                "5 complex/conditional); the sample is bounded to keep judge-API cost and runtime practical.",
                body,
            )
        )
        rows = [["Config", "Chunks", "Faith.", "Relev.", "Prec.", "Recall", "Correct.", "Avg Lat."]]
        for x in exps:
            rows.append([
                x["config"],
                str(x.get("chunks_indexed", "-")),
                f"{x['avg_faithfulness']:.2f}",
                f"{x['avg_answer_relevancy']:.2f}",
                f"{x['avg_context_precision']:.2f}",
                f"{x['avg_context_recall']:.2f}",
                f"{x['avg_answer_correctness']:.2f}",
                f"{x['avg_latency_s']:.2f}s",
            ])
        story.append(_table(rows, col_widths=[1.9*inch, 0.65*inch, 0.6*inch, 0.6*inch, 0.6*inch, 0.6*inch, 0.75*inch, 0.75*inch]))
        exp_img = Path("eval/results/experiments/experiment_comparison.png")
        if exp_img.exists():
            story.append(Spacer(1, 6))
            story.append(Image(str(exp_img), width=6.4 * inch, height=3.4 * inch))

    story.append(Paragraph("3.2 Abstention Threshold Sensitivity (measured on all 56 questions)", h2))
    cal_file = Path("eval/results/abstention_calibration.json")
    if cal_file.exists():
        cal = json.loads(cal_file.read_text(encoding="utf-8"))
        ans = [r for r in cal if r["category"] not in ("unanswerable", "irrelevant")]
        ua = [r for r in cal if r["category"] == "unanswerable"]
        ir = [r for r in cal if r["category"] == "irrelevant"]

        def pct(subset, pred):
            return f"{100.0 * sum(1 for r in subset if pred(r['top1'])) / max(1, len(subset)):.0f}%"

        trows = [["Threshold", "Answerable answered", "Unanswerable abstained", "Irrelevant abstained", "Decision accuracy"]]
        for t in (0.01, 0.10, 0.20, 0.30, 0.42, 0.50):
            correct = sum(1 for r in cal if (r["top1"] >= t) == (r["category"] not in ("unanswerable", "irrelevant")))
            trows.append([
                f"{t:.2f}",
                pct(ans, lambda s, t=t: s >= t),
                pct(ua, lambda s, t=t: s < t),
                pct(ir, lambda s, t=t: s < t),
                f"{100.0 * correct / len(cal):.1f}%",
            ])
        story.append(_table(trows, col_widths=[0.8 * inch, 1.35 * inch, 1.45 * inch, 1.35 * inch, 1.15 * inch]))
        story.append(
            Paragraph(
                "Decision accuracy counts a question as correctly decided when answerable questions are answered and "
                "unanswerable/irrelevant ones are abstained. The deployed threshold (0.42) is chosen for abstention "
                "precision in a regulated insurance context; lower thresholds answer more questions but pass "
                "off-domain queries through to the LLM.",
                body,
            )
        )

    # 4. Load Testing & Scaling
    story.append(PageBreak())
    story.append(Paragraph("4. Load Testing & Horizontal Scaling Benchmarks", h1))
    story.append(
        Paragraph(
            "Load tests were executed using Locust across 1, 10, 25, 50, and 100 concurrent users comparing 1, 2, and 4 "
            "replicas of stateless services (gateway, embedding, retrieval, generation) using simulated LLM mode (~80ms "
            "synthetic generation) to isolate infrastructure scaling from external Gemini API rate limits. Measured "
            "external limits: the Gemini free tier enforced a 20 requests/day quota on gemini-2.5-flash-lite and returned "
            "HTTP 429 (RESOURCE_EXHAUSTED) for sustained evaluation traffic on gemini-2.5-flash, which is why the real "
            "end-to-end RAG quality metrics (Section 3) are reported separately from these infrastructure benchmarks.",
            body,
        )
    )
    bench_file = Path("load_test/results/benchmark_summary.json")
    if bench_file.exists():
        b_rows = json.loads(bench_file.read_text(encoding="utf-8"))
        t_rows = [["Replicas", "Scenario", "Users", "RPS", "Avg (ms)", "P95 (ms)", "Err %", "CPU %", "Mem (MB)"]]
        for r in b_rows:
            t_rows.append([
                str(r["replicas"]),
                r["scenario"],
                str(r["users"]),
                str(r["rps"]),
                str(r["avg_ms"]),
                str(r["p95_ms"]),
                f"{r['error_rate_pct']}%",
                str(r["cpu_pct_sum"]),
                str(r["mem_mb_sum"]),
            ])
        story.append(_table(t_rows, col_widths=[0.65*inch, 0.85*inch, 0.55*inch, 0.65*inch, 0.8*inch, 0.8*inch, 0.65*inch, 0.65*inch, 0.8*inch]))
        scale_img = Path("load_test/results/scaling_comparison.png")
        if scale_img.exists():
            story.append(Spacer(1, 6))
            story.append(Image(str(scale_img), width=6.7 * inch, height=3.0 * inch))

    # 5. Reliability & Fault Tolerance
    story.append(Paragraph("5. Reliability & Fault-Tolerance Test Results", h1))
    ft_file = Path("tests/fault_tolerance_results.json")
    if ft_file.exists():
        ft = json.loads(ft_file.read_text(encoding="utf-8"))
        ft_rows = [["Failure Scenario", "Observed Result"]] + [[k, str(v)] for k, v in ft.items()]
        story.append(_table(ft_rows, col_widths=[2.8 * inch, 4.1 * inch]))

    # 6. Bottlenecks, Limitations & Improvements
    story.append(Paragraph("6. Bottlenecks, Limitations & Future Improvements", h1))
    notes = [
        "<b>Bottlenecks:</b> (1) External LLM API latency (~0.8–2.5s) and provider RPM/TPM quotas dominate end-to-end latency on uncached queries. (2) Cross-encoder CPU reranking adds ~40–120ms per query under high concurrency, which is why scaling retrieval replicas improves P95 latency. (3) OCR ingestion on scanned PDFs is CPU-bound (~1.5s/page), mitigated by running ingestion offline in an isolated container.",
        "<b>Limitations:</b> Local single-host Docker Compose benchmarks share host CPU cores across all replicas, limiting linear speedup at 4 replicas compared to multi-node Kubernetes. Exact-match Redis caching does not match paraphrased queries (semantic vector similarity caching would improve hit rate).",
        "<b>Future Improvements:</b> Deploy to Kubernetes with HorizontalPodAutoscaler (HPA) on CPU/RPS, add Redis semantic vector cache, adopt vLLM/TGI for dedicated GPU LLM serving, and add OpenTelemetry + Tempo distributed tracing.",
    ]
    for n in notes:
        story.append(Paragraph(f"• {n}", body))

    # 7. Viva Preparation & GitHub Instructions
    story.append(PageBreak())
    story.append(Paragraph("7. Viva Preparation Cheat-Sheet & GitHub Setup", h1))
    viva_qa = [
        ("Q1: Why split ingestion and query into two separate pipelines?",
         "Ingestion involves heavy PDF parsing, OCR, and batch embedding that would spike CPU/RAM and starve online user queries. Isolating them lets ingestion run in background workers without impacting P95 query latency."),
        ("Q2: Why use the same embedding model and preprocessing offline and online?",
         "Embeddings live in a specific vector space (BGE-small-en-v1.5, 384d). Using different models or mismatched text normalization/prefixes creates vector drift and degrades recall."),
        ("Q3: How did you handle scanned PDFs in the UBL dataset?",
         "Home, Motor, and Personal Accident PDFs had 0 selectable text chars. Our ingestion service checks extracted char count per page (<40) and automatically runs RapidOCR (ONNX) so all 5 policies are indexed."),
        ("Q4: How do replicas fail over if an embedding container crashes?",
         "shared/http_client.py resolves Docker DNS A-records on every call to discover all live replica IPs, shuffles them, and performs bounded exponential retries across remaining IPs. Nginx also uses resolver valid=2s + proxy_next_upstream."),
        ("Q5: How does Qdrant survive a node failure?",
         "Qdrant runs as a 2-node P2P cluster (port 6335) with shard_number=2, replication_factor=2, and write_consistency_factor=1. Every shard is replicated on both nodes, and retrieval fails over between node1 and node2."),
        ("Q6: How do you prevent hallucinations (abstention)?",
         "Two layers: (1) pre-LLM guard checks CrossEncoder sigmoid score against threshold 0.42; (2) system prompt instructs Gemini to output 'INSUFFICIENT_INFORMATION:' if evidence is missing."),
        ("Q7: How are logs and alerts wired?",
         "All services write redacted JSON logs (request_id, timings, doc IDs) to /logs/*.jsonl -> Promtail -> Loki -> Grafana. Prometheus scrapes /metrics via dns_sd_configs and evaluates 4 alert rules (HighQueryLatencyP95, HighErrorRate, ServiceUnavailable, QdrantNodeDown)."),
    ]
    for q, a in viva_qa:
        story.append(Paragraph(f"<b>{q}</b><br/>{a}", body))

    story.append(Paragraph("GitHub Repository Setup Commands (Run before submission):", h2))
    story.append(
        Paragraph(
            "git init<br/>git add .<br/>git status  # Confirm .env is ignored<br/>"
            "git commit -m \"Scalable RAGOps system for UBL Insurers Policy QA\"<br/>"
            "git branch -M main<br/>"
            "git remote add origin https://github.com/&lt;username&gt;/&lt;repo&gt;.git<br/>"
            "git push -u origin main",
            code,
        )
    )

    doc.build(story)
    print(f"Generated {out_pdf}")


if __name__ == "__main__":
    main()
