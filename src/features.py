from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping

import numpy as np
import pandas as pd
from redis.asyncio import Redis

FEATURE_NAMES = [
    "card_tx_count_1h",
    "card_tx_count_24h",
    "card_amt_sum_24h",
    "card_amt_zscore_7d",
    "device_distinct_cards_24h",
    "email_domain_risk_prior",
    "hour_of_day_sin",
    "hour_of_day_cos",
    "is_cross_border",
    "amt_log",
]
STATIC_FEATURE_NAMES = FEATURE_NAMES[5:]
DEFAULT_EMAIL_RISK = 0.032
SECONDS_1H = 3600.0
SECONDS_24H = 86400.0
SECONDS_7D = 604800.0

# All lookups end at "(current_time" and all ZREMRANGEBYSCORE upper bounds are
# strict, which keeps equal-timestamp transactions out of each other's history.
ONLINE_UPDATE_LUA = r"""
local card_key = KEYS[1]
local device_key = KEYS[2]
local email_key = KEYS[3]
local now = ARGV[1]
local minus_1h = ARGV[2]
local minus_24h = ARGV[3]
local minus_7d = ARGV[4]

redis.call('ZREMRANGEBYSCORE', card_key, '-inf', '(' .. minus_7d)
redis.call('ZREMRANGEBYSCORE', device_key, '-inf', '(' .. minus_24h)

local card_history = redis.call('ZRANGEBYSCORE', card_key, minus_7d, '(' .. now, 'WITHSCORES')
local count_1h = redis.call('ZCOUNT', card_key, minus_1h, '(' .. now)
local count_24h = redis.call('ZCOUNT', card_key, minus_24h, '(' .. now)
local device_history = redis.call('ZRANGEBYSCORE', device_key, minus_24h, '(' .. now)

local risk = redis.call('HGET', email_key, ARGV[7])
if not risk then risk = '' end
local global_risk = redis.call('HGET', email_key, '__global__')
if not global_risk then global_risk = '' end

-- Reads and the insert are one Lua execution, so concurrent calls for the same
-- card cannot observe a partially updated velocity window.
redis.call('ZADD', card_key, now, ARGV[5])
redis.call('ZADD', device_key, now, ARGV[6])
redis.call('PEXPIRE', card_key, 691200000)
redis.call('PEXPIRE', device_key, 86400000)

return {tostring(count_1h), tostring(count_24h), card_history, device_history, risk, global_risk}
"""


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def transaction_view(tx: Mapping[str, Any] | Any) -> dict[str, Any]:
    values = tx if isinstance(tx, Mapping) else tx.model_dump()
    timestamp = values.get("TransactionDT", values.get("timestamp"))
    amount = values.get("TransactionAmt", values.get("amount"))
    if timestamp is None or amount is None:
        raise ValueError("transaction requires TransactionDT and TransactionAmt")
    return {
        "transaction_id": str(values.get("TransactionID", values.get("transaction_id", ""))),
        "timestamp": float(timestamp),
        "amount": float(amount),
        "card1": _text(values.get("card1", "unknown")),
        "DeviceInfo": _text(values.get("DeviceInfo", "unknown")),
        "P_emaildomain": _text(values.get("P_emaildomain", "unknown")).lower(),
        "addr1": _text(values.get("addr1", "-1")),
        "addr2": _text(values.get("addr2", "-1")),
    }


def static_feature_values(
    timestamp: float,
    amount: float,
    addr1: Any,
    addr2: Any,
    email_domain: str,
    email_prior: Mapping[str, float] | None = None,
) -> dict[str, float]:
    hour = (timestamp % SECONDS_24H) / SECONDS_1H
    prior = DEFAULT_EMAIL_RISK if email_prior is None else float(email_prior.get(email_domain.lower(), email_prior.get("__global__", DEFAULT_EMAIL_RISK)))
    return {
        "email_domain_risk_prior": prior,
        "hour_of_day_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
        "hour_of_day_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
        "is_cross_border": float(_text(addr1) != _text(addr2)),
        "amt_log": float(np.log1p(max(amount, 0.0))),
    }


def build_offline_features(
    df: pd.DataFrame,
    email_domain_risk_prior: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    original_index = df.index
    work = df.reset_index(drop=True).copy()
    for column, fill in [("card1", "unknown"), ("DeviceInfo", "unknown"), ("P_emaildomain", "unknown")]:
        work[column] = work[column].fillna(fill).astype(str)
    work["TransactionDT"] = pd.to_numeric(work["TransactionDT"], errors="raise").astype(float)
    work["TransactionAmt"] = pd.to_numeric(work["TransactionAmt"], errors="raise").astype(float)
    work = work.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)

    times = work["TransactionDT"].to_numpy(dtype=float)
    amounts = work["TransactionAmt"].to_numpy(dtype=float)
    cards = work["card1"].to_numpy(dtype=object)
    devices = work["DeviceInfo"].to_numpy(dtype=object)

    count_1h = np.zeros(len(work), dtype=float)
    count_24h = np.zeros(len(work), dtype=float)
    amt_sum_24h = np.zeros(len(work), dtype=float)
    amt_zscore_7d = np.zeros(len(work), dtype=float)

    for positions in work.groupby("card1", sort=False).indices.values():
        group_times = times[positions]
        group_amounts = amounts[positions]
        # side="left" ends every window before the first row sharing the current timestamp.
        right = np.searchsorted(group_times, group_times, side="left")
        left_1h = np.searchsorted(group_times, group_times - SECONDS_1H, side="left")
        left_24h = np.searchsorted(group_times, group_times - SECONDS_24H, side="left")
        left_7d = np.searchsorted(group_times, group_times - SECONDS_7D, side="left")

        count_1h[positions] = right - left_1h
        count_24h[positions] = right - left_24h
        amount_cumsum = np.concatenate(([0.0], np.cumsum(group_amounts)))
        amt_sum_24h[positions] = amount_cumsum[right] - amount_cumsum[left_24h]

        # Direct per-window moments avoid catastrophic cancellation from large
        # cumulative square sums when a card history mixes small and large amounts.
        zscore = np.zeros(len(positions), dtype=float)
        for row in range(len(positions)):
            history = group_amounts[left_7d[row]:right[row]]
            if len(history) >= 2:
                mean = float(np.mean(history))
                variance = float(np.var(history, ddof=0))
                if variance > 1e-4 * max(mean * mean, 1.0):
                    zscore[row] = (group_amounts[row] - mean) / np.sqrt(variance)
        amt_zscore_7d[positions] = zscore

    device_distinct = np.zeros(len(work), dtype=float)
    for positions in work.groupby("DeviceInfo", sort=False).indices.values():
        group_times = times[positions]
        group_cards = cards[positions]
        right = np.searchsorted(group_times, group_times, side="left")
        pending = 0
        card_counts: dict[str, int] = {}
        window: deque[tuple[float, str]] = deque()
        for row, now in enumerate(group_times):
            end = int(right[row])
            while pending < end:
                event_time = float(group_times[pending])
                event_card = str(group_cards[pending])
                window.append((event_time, event_card))
                card_counts[event_card] = card_counts.get(event_card, 0) + 1
                pending += 1
            cutoff = now - SECONDS_24H
            while window and window[0][0] < cutoff:
                _, old_card = window.popleft()
                remaining = card_counts[old_card] - 1
                if remaining:
                    card_counts[old_card] = remaining
                else:
                    del card_counts[old_card]
            device_distinct[positions[row]] = len(card_counts)

    domains = work["P_emaildomain"].str.lower().to_numpy()
    prior = {} if email_domain_risk_prior is None else email_domain_risk_prior
    global_prior = float(prior.get("__global__", DEFAULT_EMAIL_RISK))
    email_risk = np.array([float(prior.get(domain, global_prior)) for domain in domains], dtype=float)
    hour = (times % SECONDS_24H) / SECONDS_1H
    features = pd.DataFrame({
        "card_tx_count_1h": count_1h,
        "card_tx_count_24h": count_24h,
        "card_amt_sum_24h": amt_sum_24h,
        "card_amt_zscore_7d": amt_zscore_7d,
        "device_distinct_cards_24h": device_distinct,
        "email_domain_risk_prior": email_risk,
        "hour_of_day_sin": np.sin(2.0 * np.pi * hour / 24.0),
        "hour_of_day_cos": np.cos(2.0 * np.pi * hour / 24.0),
        "is_cross_border": (work["addr1"].astype(str).to_numpy() != work["addr2"].astype(str).to_numpy()).astype(float),
        "amt_log": np.log1p(np.maximum(amounts, 0.0)),
    }, index=work.index)
    features = features.sort_index()
    features.index = original_index
    return features[FEATURE_NAMES]


async def update_and_fetch_online_features(
    redis: Redis,
    tx: Mapping[str, Any] | Any,
    key_prefix: str = "sentinelscore",
) -> dict[str, float]:
    view = transaction_view(tx)
    now = view["timestamp"]
    amount = view["amount"]
    card_key = f"{key_prefix}:card:{view['card1']}"
    device_key = f"{key_prefix}:device:{view['DeviceInfo']}"
    email_key = f"{key_prefix}:email_domain_risk"
    card_member = f"{view['transaction_id']}|{amount!r}"
    device_member = f"{view['transaction_id']}|{view['card1']}"

    args = [
        repr(now),
        repr(now - SECONDS_1H),
        repr(now - SECONDS_24H),
        repr(now - SECONDS_7D),
        card_member,
        device_member,
        view["P_emaildomain"],
    ]
    result = await redis.register_script(ONLINE_UPDATE_LUA)(
        keys=[card_key, device_key, email_key],
        args=args,
        client=redis,
    )
    count_1h = int(_text(result[0]))
    count_24h = int(_text(result[1]))
    card_history = result[2]
    device_history = result[3]
    risk_text = _text(result[4]) if len(result) > 4 else ""
    global_text = _text(result[5]) if len(result) > 5 else ""
    email_risk = float(risk_text) if risk_text else (float(global_text) if global_text else DEFAULT_EMAIL_RISK)

    history_amounts = [float(_text(item).rsplit("|", 1)[1]) for item in card_history[0::2]]
    history_scores = [float(_text(item)) for item in card_history[1::2]]

    prior_24h_amounts = [value for value, score in zip(history_amounts, history_scores) if score >= now - SECONDS_24H]
    amt_sum_24h = math.fsum(prior_24h_amounts) if prior_24h_amounts else 0.0
    history_n = len(history_amounts)
    if history_n >= 2:
        mean = math.fsum(history_amounts) / history_n
        variance = math.fsum((value - mean) ** 2 for value in history_amounts) / history_n
        if variance > 1e-4 * max(mean * mean, 1.0):
            zscore = (amount - mean) / math.sqrt(variance)
        else:
            zscore = 0.0
    else:
        zscore = 0.0

    device_cards = { _text(member).rsplit("|", 1)[1] for member in device_history }
    static = static_feature_values(
        now,
        amount,
        view["addr1"],
        view["addr2"],
        view["P_emaildomain"],
        {"__global__": email_risk, view["P_emaildomain"]: email_risk},
    )
    features = {
        "card_tx_count_1h": float(count_1h),
        "card_tx_count_24h": float(count_24h),
        "card_amt_sum_24h": float(amt_sum_24h),
        "card_amt_zscore_7d": float(zscore),
        "device_distinct_cards_24h": float(len(device_cards)),
        **static,
    }
    return {name: float(features[name]) for name in FEATURE_NAMES}


def histogram_distribution(values: np.ndarray | list[float], bins: int = 10) -> dict[str, list[float] | list[int]]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError("histogram requires at least one value")
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) < 2:
        center = float(values[0])
        edges = np.array([center - 0.5, center + 0.5])
    clipped = np.clip(values, edges[0], edges[-1])
    counts, _ = np.histogram(clipped, bins=edges)
    return {"edges": [float(edge) for edge in edges], "counts": [int(count) for count in counts]}


def population_stability_index(
    expected: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    bins: int = 10,
    edges: np.ndarray | list[float] | None = None,
) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("PSI requires non-empty expected and actual samples")
    if edges is None:
        candidate = np.unique(np.quantile(expected, np.linspace(0.0, 1.0, bins + 1)))
        edges = candidate if len(candidate) >= 2 else np.array([float(expected[0]) - 0.5, float(expected[0]) + 0.5])
    edges = np.asarray(edges, dtype=float)
    expected_counts, _ = np.histogram(np.clip(expected, edges[0], edges[-1]), bins=edges)
    actual_counts, _ = np.histogram(np.clip(actual, edges[0], edges[-1]), bins=edges)
    expected_props = np.maximum(expected_counts / len(expected), 1e-6)
    actual_props = np.maximum(actual_counts / len(actual), 1e-6)
    return float(np.sum((actual_props - expected_props) * np.log(actual_props / expected_props)))


def psi_from_distribution(expected_histogram: Mapping[str, Any], actual: np.ndarray | list[float]) -> float:
    edges = np.asarray(expected_histogram["edges"], dtype=float)
    counts = np.asarray(expected_histogram["counts"], dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(actual) == 0:
        raise ValueError("PSI requires a non-empty actual sample")
    actual_counts, _ = np.histogram(np.clip(actual, edges[0], edges[-1]), bins=edges)
    expected_props = np.maximum(counts / max(counts.sum(), 1.0), 1e-6)
    actual_props = np.maximum(actual_counts / len(actual), 1e-6)
    return float(np.sum((actual_props - expected_props) * np.log(actual_props / expected_props)))
