from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import lightgbm as lgb
import numpy as np
import pandas as pd
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException
from pydantic import AliasChoices, BaseModel, Field

from src.features import FEATURE_NAMES, update_and_fetch_online_features

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6381/0")
EMAIL_RISK_KEY = "sentinelscore:email_domain_risk"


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
    app.state.runtime = runtime
    yield
    await runtime.redis_client.aclose()


app = FastAPI(title="SentinelScore", version="1.0.0", lifespan=lifespan)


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


async def score_transaction(runtime: Runtime, transaction: Transaction) -> ScoreResponse:
    started = time.perf_counter()
    feature_started = time.perf_counter()
    features = await update_and_fetch_online_features(runtime.redis_client, transaction)
    feature_ms = (time.perf_counter() - feature_started) * 1000.0
    score, inference_ms, reasons = predict_with_reasons(runtime, features)
    decision = decision_for_score(runtime, score)
    total_ms = (time.perf_counter() - started) * 1000.0
    return ScoreResponse(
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
    status = "ok" if redis_status == "connected" else "degraded"
    return {
        "status": status,
        "model_version": runtime.metadata["model_version"],
        "feature_names": FEATURE_NAMES,
        "redis": redis_status,
        "redis_ms": redis_ms,
    }
