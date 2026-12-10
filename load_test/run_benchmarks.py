from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib.pyplot as plt

SCENARIOS = [
    ("Baseline", 1, "15s"),
    ("Light", 10, "20s"),
    ("Moderate", 25, "25s"),
    ("High", 50, "25s"),
    ("Peak", 100, "25s"),
]
REPLICA_COUNTS = [1, 2, 4]
PROM_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")


def _prom_query(expr: str) -> float:
    try:
        r = httpx.get(f"{PROM_URL}/api/v1/query", params={"query": expr}, timeout=5.0)
        res = r.json().get("data", {}).get("result", [])
        if res:
            return round(float(res[0]["value"][1]), 3)
    except Exception:
        pass
    return 0.0


def _scale_stack(replicas: int) -> None:
    print(f"\n=== Scaling stateless services to {replicas} replica(s) ===")
    subprocess.run(
        [
            "docker",
            "compose",
            "up",
            "-d",
            "--no-recreate",
            "--scale",
            f"embedding={replicas}",
            "--scale",
            f"retrieval={replicas}",
            "--scale",
            f"generation={replicas}",
            "--scale",
            f"gateway={replicas}",
        ],
        check=True,
    )
    # Wait for gateway health
    for _ in range(30):
        try:
            r = httpx.get(f"{GATEWAY_URL}/health", timeout=3.0)
            if r.status_code == 200:
                time.sleep(3)
                return
        except Exception:
            pass
        time.sleep(2)


def main() -> None:
    out_dir = Path("load_test/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for replicas in REPLICA_COUNTS:
        _scale_stack(replicas)
        for name, users, duration in SCENARIOS:
            prefix = out_dir / f"r{replicas}_{name.lower()}"
            spawn_rate = max(1, min(users, 20))
            cmd = [
                sys.executable,
                "-m",
                "locust",
                "-f",
                "load_test/locustfile.py",
                "--headless",
                "-u",
                str(users),
                "-r",
                str(spawn_rate),
                "-t",
                duration,
                "--host",
                GATEWAY_URL,
                "--csv",
                str(prefix),
                "--only-summary",
            ]
            print(f"Running {name} ({users} users, {replicas} replicas)...")
            subprocess.run(cmd, check=False)

            stats_file = Path(f"{prefix}_stats.csv")
            if stats_file.exists():
                with stats_file.open(encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        if row["Name"] == "Aggregated":
                            reqs = int(row["Request Count"])
                            fails = int(row["Failure Count"])
                            all_rows.append(
                                {
                                    "replicas": replicas,
                                    "scenario": name,
                                    "users": users,
                                    "requests": reqs,
                                    "failures": fails,
                                    "error_rate_pct": round((fails / max(1, reqs)) * 100, 2),
                                    "rps": round(float(row["Requests/s"]), 2),
                                    "avg_ms": round(float(row["Average Response Time"]), 2),
                                    "p95_ms": round(float(row["95%"]), 2),
                                    "cpu_pct_sum": _prom_query("sum(rag_service_cpu_percent)"),
                                    "mem_mb_sum": round(_prom_query("sum(rag_service_memory_bytes)") / (1024 * 1024), 1),
                                }
                            )

    (out_dir / "benchmark_summary.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    # Generate comparative plots
    if all_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for r in REPLICA_COUNTS:
            sub = [x for x in all_rows if x["replicas"] == r]
            if not sub:
                continue
            users_x = [x["users"] for x in sub]
            ax1.plot(users_x, [x["rps"] for x in sub], marker="o", label=f"{r} replica(s)")
            ax2.plot(users_x, [x["p95_ms"] for x in sub], marker="s", label=f"{r} replica(s)")

        ax1.set_title("Throughput vs Concurrent Users")
        ax1.set_xlabel("Concurrent Users")
        ax1.set_ylabel("Requests / sec (RPS)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.set_title("P95 Latency vs Concurrent Users")
        ax2.set_xlabel("Concurrent Users")
        ax2.set_ylabel("P95 Latency (ms)")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(out_dir / "scaling_comparison.png", dpi=160)
        print("Saved plots to", out_dir / "scaling_comparison.png")

    # Restore default 1 replica
    _scale_stack(1)


if __name__ == "__main__":
    main()
