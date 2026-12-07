from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import asyncpg
import lightgbm as lgb
import numpy as np
import pandas as pd
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AliasChoices, BaseModel, Field

from src.features import FEATURE_NAMES, psi_from_distribution, update_and_fetch_online_features

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))
STATIC_DIR = ROOT / "static"
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6381/0")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5434/sentinelscore")
EMAIL_RISK_KEY = "sentinelscore:email_domain_risk"
logger = logging.getLogger("sentinelscore.audit")


class Transaction(BaseModel):
    TransactionID: str = Field(
        default_factory=lambda: uuid4().hex,
        validation_alias=AliasChoices("TransactionID", "transaction_id"),
    )
    TransactionDT: float = Field(validation_alias=AliasChoices("TransactionDT", "timestamp"))
    TransactionAmt: float = Field(gt=0, validation_alias=AliasChoices("TransactionAmt", "amount"))
    card1: str = Field(default="unknown", validation_alias=AliasChoices("card1", "card_id"))
    DeviceInfo: str = Field(default="unknown", validation_alias=AliasChoices("DeviceInfo", "device_id"))
    P_emaildomain: str = Field(default="unknown", validation_alias=AliasChoices("P_emaildomain", "email_domain"))
    addr1: int | str = Field(default=1, validation_alias=AliasChoices("addr1", "card_country"))
    addr2: int | str = Field(default=1, validation_alias=AliasChoices("addr2", "merchant_country"))


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=100)


class Reason(BaseModel):
    feature: str
    value: float
    shap_contribution: float


class ScoreResponse(BaseModel):
    transaction_id: str
    score: float
    decision: str
    top_3_reasons: list[Reason]
    features: dict[str, float]
    feature_ms: float
    inference_ms: float
    total_ms: float
    model_version: str


class BatchResponse(BaseModel):
    count: int
    batch_ms: float
    results: list[ScoreResponse]


@dataclass
class Runtime:
    redis_client: redis.Redis
    booster: lgb.Booster
    metadata: dict[str, Any]
    pool: asyncpg.Pool | None = None
    background_tasks: set[asyncio.Task[None]] = field(default_factory=set)


def load_runtime() -> Runtime:
    metadata_path = ARTIFACT_DIR / "metadata.json"
    model_path = ARTIFACT_DIR / "model.lgb"
    if not metadata_path.exists() or not model_path.exists():
        raise RuntimeError("artifacts/model.lgb and artifacts/metadata.json are required; run python -m src.train")
    metadata = json.loads(metadata_path.read_text())
    if metadata["feature_names"] != FEATURE_NAMES:
        raise RuntimeError("metadata feature order does not match the feature contract")
    return Runtime(
        redis_client=redis.from_url(REDIS_URL, decode_responses=True),
        booster=lgb.Booster(model_file=str(model_path)),
        metadata=metadata,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = load_runtime()
    await runtime.redis_client.hset(EMAIL_RISK_KEY, mapping=runtime.metadata["email_domain_risk_prior"])
    await runtime.redis_client.ping()
    runtime.pool = await asyncpg.create_pool(dsn=DATABASE_URL, min_size=2, max_size=10)
    async with runtime.pool.acquire() as connection:
        await connection.execute("""
            CREATE TABLE IF NOT EXISTS scoring_audit_log (
                id BIGSERIAL PRIMARY KEY,
                transaction_id TEXT NOT NULL,
                scored_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                transaction_dt DOUBLE PRECISION NOT NULL,
                probability DOUBLE PRECISION NOT NULL,
                decision TEXT NOT NULL,
                feature_ms DOUBLE PRECISION NOT NULL,
                inference_ms DOUBLE PRECISION NOT NULL,
                total_ms DOUBLE PRECISION NOT NULL,
                features JSONB NOT NULL,
                reasons JSONB NOT NULL
            )
        """)
        await connection.execute(
            "CREATE INDEX IF NOT EXISTS scoring_audit_log_scored_at_idx ON scoring_audit_log (scored_at DESC)"
        )
        await connection.execute("SELECT 1")
    app.state.runtime = runtime
    try:
        yield
    finally:
        if runtime.background_tasks:
            await asyncio.gather(*runtime.background_tasks, return_exceptions=True)
        await runtime.pool.close()
        await runtime.redis_client.aclose()


app = FastAPI(title="SentinelScore", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[item.strip() for item in os.getenv("CORS_ORIGINS", "").split(",") if item.strip()], allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


def predict_with_reasons(runtime: Runtime, features: dict[str, float]) -> tuple[float, float, list[Reason]]:
    frame = pd.DataFrame([[features[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
    start = time.perf_counter()
    contributions = np.asarray(runtime.booster.predict(frame, pred_contrib=True)[0], dtype=float)
    inference_ms = (time.perf_counter() - start) * 1000.0
    # The final contribution is the raw-score bias; sigmoid(sum(contributions))
    # avoids a second model call and keeps TreeSHAP and probability consistent.
    score = float(1.0 / (1.0 + np.exp(-np.sum(contributions))))
    feature_contributions = contributions[:-1]
    top_indices = np.argsort(-feature_contributions, kind="stable")[:3]
    reasons = [
        Reason(
            feature=FEATURE_NAMES[index],
            value=float(features[FEATURE_NAMES[index]]),
            shap_contribution=float(feature_contributions[index]),
        )
        for index in top_indices
    ]
    return score, inference_ms, reasons


def decision_for_score(runtime: Runtime, score: float) -> str:
    if score < runtime.metadata["t_stepup"]:
        return "APPROVE"
    if score >= runtime.metadata["t_decline"]:
        return "DECLINE"
    return "STEP_UP_2FA"


async def insert_audit_row(runtime: Runtime, transaction: Transaction, response: ScoreResponse) -> None:
    if runtime.pool is None:
        return
    async with runtime.pool.acquire() as connection:
        await connection.execute(
            """
            INSERT INTO scoring_audit_log (
                transaction_id, transaction_dt, probability, decision,
                feature_ms, inference_ms, total_ms, features, reasons
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            transaction.TransactionID,
            transaction.TransactionDT,
            response.score,
            response.decision,
            response.feature_ms,
            response.inference_ms,
            response.total_ms,
            json.dumps(response.features),
            json.dumps([reason.model_dump() for reason in response.top_3_reasons]),
        )


def persist_audit_row(runtime: Runtime, transaction: Transaction, response: ScoreResponse) -> None:
    task = asyncio.create_task(insert_audit_row(runtime, transaction, response))
    runtime.background_tasks.add(task)
    task.add_done_callback(runtime.background_tasks.discard)


async def score_transaction(runtime: Runtime, transaction: Transaction) -> ScoreResponse:
    started = time.perf_counter()
    feature_started = time.perf_counter()
    features = await update_and_fetch_online_features(runtime.redis_client, transaction)
    feature_ms = (time.perf_counter() - feature_started) * 1000.0
    score, inference_ms, reasons = predict_with_reasons(runtime, features)
    decision = decision_for_score(runtime, score)
    total_ms = (time.perf_counter() - started) * 1000.0
    response = ScoreResponse(
        transaction_id=transaction.TransactionID,
        score=score,
        decision=decision,
        top_3_reasons=reasons,
        features=features,
        feature_ms=feature_ms,
        inference_ms=inference_ms,
        total_ms=total_ms,
        model_version=runtime.metadata["model_version"],
    )
    persist_audit_row(runtime, transaction, response)
    return response


@app.post("/v1/score", response_model=ScoreResponse)
async def score(transaction: Transaction) -> ScoreResponse:
    runtime: Runtime = app.state.runtime
    try:
        return await score_transaction(runtime, transaction)
    except redis.RedisError as exc:
        raise HTTPException(status_code=503, detail=f"feature store unavailable: {exc}") from exc


@app.post("/v1/score/batch", response_model=BatchResponse)
async def score_batch(request: BatchRequest) -> BatchResponse:
    runtime: Runtime = app.state.runtime
    started = time.perf_counter()
    results: list[ScoreResponse] = []
    try:
        # Sequential entity updates preserve causal ordering inside one batch.
        for transaction in request.transactions:
            results.append(await score_transaction(runtime, transaction))
    except redis.RedisError as exc:
        raise HTTPException(status_code=503, detail=f"feature store unavailable: {exc}") from exc
    return BatchResponse(count=len(results), batch_ms=(time.perf_counter() - started) * 1000.0, results=results)


def psi_status(value: float) -> str:
    if value < 0.10:
        return "STABLE"
    if value <= 0.20:
        return "MONITOR"
    return "DRIFT_ALERT"


@app.get("/v1/monitoring/drift")
async def monitoring_drift(
    limit: int = Query(default=5000, ge=30, le=20000),
) -> dict[str, Any]:
    runtime: Runtime = app.state.runtime
    if runtime.pool is None:
        raise HTTPException(status_code=503, detail="audit database is not initialized")
    async with runtime.pool.acquire() as connection:
        rows = await connection.fetch(
            "SELECT probability, features FROM scoring_audit_log ORDER BY scored_at DESC LIMIT $1",
            limit,
        )
    if len(rows) < 30:
        return {
            "status": "INSUFFICIENT_SAMPLE",
            "transaction_count": len(rows),
            "minimum_required": 30,
            "model_version": runtime.metadata["model_version"],
        }

    probabilities = np.array([float(row["probability"]) for row in rows])
    feature_rows = [
        json.loads(row["features"]) if isinstance(row["features"], str) else row["features"]
        for row in rows
    ]
    baselines = runtime.metadata["baseline_histograms"]
    score_psi = psi_from_distribution(baselines["score"], probabilities)
    feature_psi = {
        name: psi_from_distribution(baselines["features"][name], [row[name] for row in feature_rows])
        for name in FEATURE_NAMES
    }
    max_feature = max(feature_psi, key=lambda name: feature_psi[name])
    overall_psi = max(score_psi, feature_psi[max_feature])
    return {
        "status": psi_status(overall_psi),
        "score_status": psi_status(score_psi),
        "score_psi": score_psi,
        "feature_psi": feature_psi,
        "max_feature": max_feature,
        "max_feature_psi": feature_psi[max_feature],
        "overall_psi": overall_psi,
        "transaction_count": len(rows),
        "window": "most recent scored transactions",
        "model_version": runtime.metadata["model_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    runtime: Runtime = app.state.runtime
    started = time.perf_counter()
    try:
        await runtime.redis_client.ping()
        redis_ms = (time.perf_counter() - started) * 1000.0
        redis_status = "connected"
    except redis.RedisError:
        redis_ms = None
        redis_status = "disconnected"

    postgres_status = "disconnected"
    postgres_ms: float | None = None
    if runtime.pool is not None:
        started = time.perf_counter()
        try:
            async with runtime.pool.acquire() as connection:
                await connection.execute("SELECT 1")
            postgres_ms = (time.perf_counter() - started) * 1000.0
            postgres_status = "connected"
        except (asyncpg.PostgresError, OSError):
            postgres_status = "disconnected"

    status = "ok" if redis_status == "connected" and postgres_status == "connected" else "degraded"
    return {
        "status": status,
        "model_version": runtime.metadata["model_version"],
        "feature_names": FEATURE_NAMES,
        "redis": redis_status,
        "redis_ms": redis_ms,
        "postgres": postgres_status,
        "postgres_ms": postgres_ms,
    }
