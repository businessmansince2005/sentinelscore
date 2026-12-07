from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
import redis.asyncio as redis

from src.features import FEATURE_NAMES, build_offline_features, population_stability_index, update_and_fetch_online_features
from src.train import METADATA_FILE, MODEL_FILE, train_model

SERVICE_URL = "http://localhost:8002"
REDIS_TEST_URL = "redis://localhost:6381/15"


@pytest.fixture(scope="session")
def metadata() -> dict:
    if not MODEL_FILE.exists() or not METADATA_FILE.exists():
        train_model()
    return json.loads(METADATA_FILE.read_text())


def test_temporal_leakage_from_future_labels_and_amounts() -> None:
    rows = []
    for index in range(12):
        rows.append({
            "TransactionID": f"leak-{index}",
            "TransactionDT": float(index * 60),
            "TransactionAmt": 20.0 + index,
            "card1": "leak-card",
            "DeviceInfo": "leak-device",
            "P_emaildomain": "gmail.com",
            "addr1": 1,
            "addr2": 1,
            "isFraud": index % 2,
        })
    original = pd.DataFrame(rows)
    mutated = original.copy()
    future = mutated["TransactionDT"] > original.loc[5, "TransactionDT"]
    mutated.loc[future, "TransactionAmt"] *= 100.0
    mutated.loc[future, "isFraud"] = 1 - mutated.loc[future, "isFraud"]
    prior = {"__global__": 0.032, "gmail.com": 0.01}
    before = build_offline_features(original, prior).loc[5, FEATURE_NAMES].to_numpy()
    after = build_offline_features(mutated, prior).loc[5, FEATURE_NAMES].to_numpy()
    assert np.array_equal(before, after)


def test_online_offline_feature_parity() -> None:
    rows = []
    start = 1_700_000_000.0
    for index in range(50):
        rows.append({
            "TransactionID": f"parity-{index}",
            "TransactionDT": start + index * 73.0,
            "TransactionAmt": 10.0 + (index % 7) * 13.5,
            "card1": f"card-{index % 5}",
            "DeviceInfo": f"device-{index % 4}",
            "P_emaildomain": ["gmail.com", "yahoo.com", "burner.example"][index % 3],
            "addr1": 1,
            "addr2": 1 if index % 9 else 4,
        })
    frame = pd.DataFrame(rows)
    prior = {"__global__": 0.032, "gmail.com": 0.01, "yahoo.com": 0.02, "burner.example": 0.61}
    offline = build_offline_features(frame, prior)

    async def run_online() -> pd.DataFrame:
        client = redis.Redis.from_url(REDIS_TEST_URL, decode_responses=True)
        try:
            await client.flushdb()
            await client.hset("sentinelscore:email_domain_risk", mapping=prior)
            online = [await update_and_fetch_online_features(client, row) for row in rows]
            return pd.DataFrame(online)[FEATURE_NAMES]
        finally:
            await client.aclose()

    online = asyncio.run(run_online())
    max_difference = float((offline - online).abs().max().max())
    assert max_difference < 1e-5


def test_card_testing_velocity_burst_escalates(metadata: dict) -> None:
    deadline = time.time() + 120.0
    with httpx.Client(base_url=SERVICE_URL, timeout=10.0) as client:
        while time.time() < deadline:
            try:
                health = client.get("/health").json()
                if health.get("status") == "ok":
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        else:
            pytest.fail("scoring service did not become healthy on port 8002")

        card = f"pytest-burst-{int(time.time())}"
        device = f"pytest-burst-device-{card}"
        start = time.time()
        responses = []
        for index in range(5):
            # card-testing burst: rapid small authorizations followed by a high-value drain.
            amount = 4.0 + index if index < 4 else 900.0
            payload = {
                "TransactionID": f"{card}-{index}",
                "TransactionDT": start + index * 90.0,
                "TransactionAmt": amount,
                "card1": card,
                "DeviceInfo": device,
                "P_emaildomain": "gmail.com",
                "addr1": 1,
                "addr2": 1,
            }
            response = client.post("/v1/score", json=payload)
            response.raise_for_status()
            responses.append(response.json())

    assert responses[0]["decision"] == "APPROVE"
    assert responses[-1]["decision"] in {"STEP_UP_2FA", "DECLINE"}
    assert responses[-1]["features"]["card_tx_count_1h"] == 4.0
    assert any(reason["feature"] == "card_tx_count_1h" for reason in responses[-1]["top_3_reasons"])


def test_cost_matrix_calibration(metadata: dict) -> None:
    assert metadata["t_stepup"] < metadata["t_decline"]
    validation = metadata["cost_evaluation"]["validation"]
    assert validation["expected_loss_per_10k"] < validation["naive_050_expected_loss_per_10k"]


def test_psi_drift_detector() -> None:
    rng = np.random.default_rng(7)
    expected = rng.normal(0.0, 1.0, size=20_000)
    identical_psi = population_stability_index(expected, expected.copy(), bins=10)
    shifted_psi = population_stability_index(expected, expected + 6.0, bins=10)
    assert identical_psi < 0.05
    assert shifted_psi > 0.20
