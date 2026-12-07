from __future__ import annotations

import asyncio
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import numpy as np
import redis.asyncio as redis

from src.dataset import load_transactions, make_temporal_splits
from src.features import FEATURE_NAMES
from src.train import (
    ARTIFACT_DIR,
    METADATA_FILE,
    classification_metrics,
    expected_loss_per_10k,
    naive_expected_loss_per_10k,
)

ROOT = Path(__file__).resolve().parents[1]
SERVICE_URL = os.getenv("SERVICE_URL", "http://localhost:8002").rstrip("/")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6381/0")
REQUESTS_PER_TIER = 1000
CONCURRENCY_TIERS = [1, 10, 25]
EMAIL_RISK_KEY = "sentinelscore:email_domain_risk"


def run_training() -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "src.train"]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"training failed: {completed.stderr}\n{completed.stdout}")
    return completed


async def wait_for_service(client: httpx.AsyncClient, timeout_seconds: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_error = "service did not respond"
    while time.monotonic() < deadline:
        try:
            response = await client.get(f"{SERVICE_URL}/health", timeout=5.0)
            payload = response.json()
            if response.status_code == 200 and payload.get("status") == "ok" and payload.get("postgres") == "connected":
                return payload
            last_error = json.dumps(payload)
        except httpx.HTTPError as exc:
            last_error = str(exc)
        await asyncio.sleep(1.0)
    raise RuntimeError(f"scoring service at {SERVICE_URL} is not healthy: {last_error}")


def percentile_block(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "mean": float(np.mean(array)),
        "max": float(np.max(array)),
    }


async def reset_feature_store(client: redis.Redis, metadata: dict[str, Any]) -> None:
    await client.flushdb()
    await client.hset(EMAIL_RISK_KEY, mapping=metadata["email_domain_risk_prior"])


def payload_for(row: Any, tier: int, index: int, run_id: str) -> dict[str, Any]:
    return {
        "TransactionID": f"bench-{run_id}-{tier}-{index}-{row['TransactionID']}",
        "TransactionDT": float(row["TransactionDT"]),
        "TransactionAmt": float(row["TransactionAmt"]),
        "card1": str(row["card1"]),
        "DeviceInfo": str(row["DeviceInfo"]),
        "P_emaildomain": str(row["P_emaildomain"]),
        "addr1": int(row["addr1"]),
        "addr2": int(row["addr2"]),
    }


async def run_tier(
    client: httpx.AsyncClient,
    sample: Any,
    tier: int,
    run_id: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(tier)
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    async def call(index: int) -> None:
        payload = payload_for(sample.iloc[index], tier, index, run_id)
        async with semaphore:
            started = time.perf_counter()
            try:
                response = await client.post(f"{SERVICE_URL}/v1/score", json=payload)
                latency_ms = (time.perf_counter() - started) * 1000.0
                if response.status_code != 200:
                    errors.append(f"{payload['TransactionID']}: HTTP {response.status_code} {response.text[:200]}")
                    return
                body = response.json()
                results.append({
                    "label": int(sample.iloc[index]["isFraud"]),
                    "score": float(body["score"]),
                    "decision": body["decision"],
                    "client_latency_ms": latency_ms,
                    "feature_ms": float(body["feature_ms"]),
                    "inference_ms": float(body["inference_ms"]),
                    "total_ms": float(body["total_ms"]),
                })
            except httpx.HTTPError as exc:
                errors.append(f"{payload['TransactionID']}: {exc}")

    started = time.perf_counter()
    await asyncio.gather(*(call(index) for index in range(len(sample))))
    elapsed_seconds = time.perf_counter() - started
    if errors:
        raise RuntimeError(f"live benchmark tier {tier} had {len(errors)} failed requests; first: {errors[0]}")
    if len(results) != REQUESTS_PER_TIER:
        raise RuntimeError(f"live benchmark tier {tier} returned {len(results)} results")

    labels = np.array([row["label"] for row in results], dtype=int)
    scores = np.array([row["score"] for row in results], dtype=float)
    decision_counts = {decision: sum(1 for row in results if row["decision"] == decision) for decision in ["APPROVE", "STEP_UP_2FA", "DECLINE"]}
    return {
        "concurrency": tier,
        "requests": len(results),
        "elapsed_seconds": elapsed_seconds,
        "throughput_req_s": len(results) / elapsed_seconds,
        "client_latency_ms": percentile_block([row["client_latency_ms"] for row in results]),
        "service_feature_ms": percentile_block([row["feature_ms"] for row in results]),
        "service_inference_ms": percentile_block([row["inference_ms"] for row in results]),
        "service_total_ms": percentile_block([row["total_ms"] for row in results]),
        "decision_counts": decision_counts,
        "metrics": classification_metrics(labels, scores),
        "expected_loss_per_10k": expected_loss_per_10k(labels, scores, float(metadata["t_stepup"]), float(metadata["t_decline"])),
        "naive_050_expected_loss_per_10k": naive_expected_loss_per_10k(labels, scores),
        "results": results,
    }


async def run_benchmark() -> dict[str, Any]:
    training = run_training()
    metadata = json.loads(METADATA_FILE.read_text())

    frame = load_transactions()
    _, _, test = make_temporal_splits(frame)
    sample = test.sample(n=REQUESTS_PER_TIER, random_state=20260107).sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    run_id = uuid4().hex[:12]

    redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
        health = await wait_for_service(client)
        await reset_feature_store(redis_client, metadata)
        for index in range(20):
            warm_payload = payload_for(sample.iloc[index % len(sample)], 0, index, run_id)
            response = await client.post(f"{SERVICE_URL}/v1/score", json=warm_payload)
            response.raise_for_status()

        tier_reports: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        limits = {tier: httpx.Limits(max_connections=max(4, tier), max_keepalive_connections=max(4, tier)) for tier in CONCURRENCY_TIERS}
        for tier in CONCURRENCY_TIERS:
            await reset_feature_store(redis_client, metadata)
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0), limits=limits[tier]) as tier_client:
                report = await run_tier(tier_client, sample, tier, run_id, metadata)
            tier_reports.append({key: value for key, value in report.items() if key != "results"})
            all_results.extend(report["results"])

        labels = np.array([row["label"] for row in all_results], dtype=int)
        scores = np.array([row["score"] for row in all_results], dtype=float)
        live_metrics = classification_metrics(labels, scores)
        live_cost = {
            "expected_loss_per_10k": expected_loss_per_10k(labels, scores, metadata["t_stepup"], metadata["t_decline"]),
            "naive_050_expected_loss_per_10k": naive_expected_loss_per_10k(labels, scores),
        }
        live_cost["loss_reduction_usd_per_10k"] = live_cost["naive_050_expected_loss_per_10k"] - live_cost["expected_loss_per_10k"]
        live_cost["loss_reduction_pct"] = live_cost["loss_reduction_usd_per_10k"] / live_cost["naive_050_expected_loss_per_10k"] * 100.0
        decision_counts = {decision: sum(1 for row in all_results if row["decision"] == decision) for decision in ["APPROVE", "STEP_UP_2FA", "DECLINE"]}

        drift_payload: dict[str, Any] | None = None
        for _ in range(20):
            response = await client.get(f"{SERVICE_URL}/v1/monitoring/drift", params={"limit": 10000})
            response.raise_for_status()
            drift_payload = response.json()
            if drift_payload.get("transaction_count", 0) >= len(all_results):
                break
            await asyncio.sleep(0.5)

    await redis_client.aclose()

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_command": "python -m src.benchmark",
        "service_base_url": SERVICE_URL,
        "redis_url": REDIS_URL,
        "run_id": run_id,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "training": {
            "command": " ".join(training.args),
            "returncode": training.returncode,
            "stdout": training.stdout,
            "stderr": training.stderr,
        },
        "model_version": metadata["model_version"],
        "dataset": metadata["dataset"],
        "feature_names": FEATURE_NAMES,
        "thresholds": {"t_stepup": metadata["t_stepup"], "t_decline": metadata["t_decline"]},
        "cost_matrix": metadata["cost_matrix"],
        "offline_ablation": metadata["offline"],
        "offline_cost_evaluation": metadata["cost_evaluation"],
        "live_evaluation": {
            "transaction_count": len(all_results),
            "requests_per_tier": REQUESTS_PER_TIER,
            "concurrency_tiers": CONCURRENCY_TIERS,
            "metrics": live_metrics,
            "cost": live_cost,
            "decision_counts": decision_counts,
        },
        "latency_tiers": tier_reports,
        "drift_after_benchmark": drift_payload,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ARTIFACT_DIR / "benchmark_results.json"
    output_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_benchmark()), indent=2, sort_keys=True))
