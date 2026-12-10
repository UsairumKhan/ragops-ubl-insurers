from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib.pyplot as plt

INGESTION_URL = os.getenv("INGESTION_URL", "http://localhost:8004")

CONFIGS = [
    {"name": "A_chunk256_ov10_k3_dense", "chunk_size": 256, "overlap": 26, "top_k": 3, "hybrid": False, "rerank": False},
    {"name": "B_chunk512_ov10_k5_hybrid_rerank", "chunk_size": 512, "overlap": 51, "top_k": 5, "hybrid": True, "rerank": True},
    {"name": "C_chunk1024_ov20_k10_hybrid_rerank", "chunk_size": 1024, "overlap": 205, "top_k": 10, "hybrid": True, "rerank": True},
    {"name": "D_chunk512_ov0_k5_hybrid_norerank", "chunk_size": 512, "overlap": 0, "top_k": 5, "hybrid": True, "rerank": False},
]


def main() -> None:
    out_dir = Path("eval/results/experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    with httpx.Client(
        timeout=900.0,
        transport=httpx.HTTPTransport(local_address="0.0.0.0", retries=2),
    ) as client:
        for cfg in CONFIGS:
            col = f"exp_{cfg['name']}"
            print(f"\n>>> Running experiment {cfg['name']} (collection={col})")
            ing_res = None
            for attempt in range(1, 4):
                try:
                    ing = client.post(
                        f"{INGESTION_URL}/ingest",
                        json={
                            "directory": "/data/raw",
                            "chunk_size": cfg["chunk_size"],
                            "chunk_overlap": cfg["overlap"],
                            "collection_name": col,
                            "force_reindex": False,
                        },
                    )
                    ing.raise_for_status()
                    ing_res = ing.json()
                    break
                except httpx.HTTPError as exc:
                    print(f"    ingest attempt {attempt} failed ({exc!r}); retrying in 20s")
                    time.sleep(20)
            if ing_res is None:
                raise RuntimeError(f"Ingestion failed for {col} after retries")
            print(f"Ingested {ing_res['total_chunks_indexed']} chunks in {ing_res['duration_ms']} ms")

            out_file = out_dir / f"{cfg['name']}.json"
            cmd = [
                sys.executable,
                "eval/run_ragas_eval.py",
                "--dataset",
                "eval/dataset.json",
                "--out",
                str(out_file),
                "--top-k",
                str(cfg["top_k"]),
                "--collection",
                col,
                "--limit",
                "20",
                "--sleep",
                "0.8",
                "--hybrid" if cfg["hybrid"] else "--no-hybrid",
                "--rerank" if cfg["rerank"] else "--no-rerank",
            ]
            for attempt in range(1, 4):
                try:
                    subprocess.run(cmd, check=True)
                    break
                except subprocess.CalledProcessError:
                    print(f"    eval attempt {attempt} failed; resuming evaluation after 45s (partial results are kept)")
                    time.sleep(45)
            else:
                raise RuntimeError(f"Evaluation failed for {cfg['name']} after retries")
            res = json.loads(out_file.read_text(encoding="utf-8"))["summary"]
            res["config"] = cfg["name"]
            res["chunks_indexed"] = ing_res["total_chunks_indexed"]
            summaries.append(res)

    summary_path = out_dir / "experiment_comparison.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    # Plot quality vs latency
    names = [s["config"].split("_")[0] for s in summaries]
    faith = [s["avg_faithfulness"] for s in summaries]
    corr = [s["avg_answer_correctness"] for s in summaries]
    lat = [s["avg_latency_s"] for s in summaries]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    x = range(len(names))
    ax1.bar([i - 0.18 for i in x], faith, width=0.35, label="Faithfulness", color="#2563eb")
    ax1.bar([i + 0.18 for i in x], corr, width=0.35, label="Answer Correctness", color="#10b981")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Quality Score (0-1)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(names)
    ax2 = ax1.twinx()
    ax2.plot(list(x), lat, color="#ef4444", marker="o", linewidth=2, label="Avg Latency (s)")
    ax2.set_ylabel("Avg Latency (s)")
    plt.title("RAG Experimental Evaluation: Quality vs Latency")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "experiment_comparison.png", dpi=160)
    print("\nSaved experiment comparison to", summary_path)


if __name__ == "__main__":
    main()
