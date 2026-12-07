from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRANSACTION_FILE = DATA_DIR / "train_transaction.csv"
SECONDS_90_DAYS = 90 * 24 * 3600
BASE_TRANSACTIONS = 117_200
BURST_GROUPS = 350
BURST_SIZE = 8
TOTAL_TRANSACTIONS = BASE_TRANSACTIONS + BURST_GROUPS * BURST_SIZE
CARD_COUNT = 3_000

REQUIRED_COLUMNS = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "P_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "ip_subnet",
    "isFraud",
]

DOMAINS = np.array([
    "gmail.com", "yahoo.com", "outlook.com", "proton.me", "aol.com",
    "icloud.com", "hotmail.com", "company-mail.example", "mailinator.com",
    "tempmail.net", "burner.example",
])
SUSPICIOUS_DOMAINS = DOMAINS[-3:]
DRIFT_DOMAINS = np.array([f"drift-{idx}.example" for idx in range(120)])
RING_DEVICE_COUNT = 70


def _calibrate_intercept(risk_factors: np.ndarray, target_count: float) -> float:
    low, high = -20.0, 20.0
    for _ in range(80):
        midpoint = (low + high) / 2.0
        expected = float(np.sum(1.0 / (1.0 + np.exp(-(midpoint + risk_factors)))))
        if expected < target_count:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def generate_transactions(path: Path = TRANSACTION_FILE) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260107)

    base_count = BASE_TRANSACTIONS
    card_index = np.arange(CARD_COUNT)
    card_weights = 1.0 / (card_index + 10.0) ** 0.58
    card_weights /= card_weights.sum()
    base_cards = rng.choice(card_index, size=base_count, p=card_weights)
    base_dt = rng.uniform(0.0, SECONDS_90_DAYS, size=base_count)

    card_log_mean = rng.normal(4.05, 0.55, size=CARD_COUNT)
    card_log_mean = np.clip(card_log_mean, 2.8, 5.2)
    base_amount = np.exp(rng.normal(card_log_mean[base_cards], 0.65))
    base_amount = np.clip(base_amount, 1.0, 10_000.0)

    card_domain_idx = rng.integers(0, len(DOMAINS) - 3, size=CARD_COUNT)
    card_domain = DOMAINS[card_domain_idx]
    card_device = np.array([f"dev_{idx}" for idx in rng.integers(0, 4_500, size=CARD_COUNT)])
    card_ip = np.array([f"10.{idx % 250}.{(idx // 250) % 250}.0/24" for idx in range(CARD_COUNT)])
    card_home_country = rng.choice(np.array([1, 1, 1, 2, 3]), size=CARD_COUNT)

    domains = card_domain[base_cards].copy()
    devices = card_device[base_cards].copy()
    ips = card_ip[base_cards].copy()
    addr1 = card_home_country[base_cards].copy()
    addr2 = addr1.copy()
    cross_border = rng.random(base_count) < 0.045
    foreign = rng.choice(np.array([2, 3, 4, 5, 6]), size=int(cross_border.sum()))
    addr2[cross_border] = foreign

    new_device = rng.random(base_count) < 0.018
    devices[new_device] = np.array([f"newdev_{idx}" for idx in np.flatnonzero(new_device)])
    new_domain = rng.random(base_count) < 0.014
    domains[new_domain] = rng.choice(SUSPICIOUS_DOMAINS, size=int(new_domain.sum()))
    new_ip = rng.random(base_count) < 0.020
    ips[new_ip] = np.array([f"198.{100 + idx % 100}.7.0/24" for idx in np.flatnonzero(new_ip)])

    log_amount = np.log(base_amount)
    amount_z = (log_amount - card_log_mean[base_cards]) / 0.65
    high_ticket = log_amount > np.quantile(log_amount, 0.93)
    risk_factors = (
        1.15 * np.clip(amount_z - 1.4, 0.0, None)
        + 2.15 * (new_device & cross_border & high_ticket)
        + 1.05 * (new_domain & high_ticket)
        + 0.65 * (new_ip & cross_border)
        + 0.28 * cross_border
    )
    intercept = _calibrate_intercept(risk_factors, target_count=1_000.0)
    is_fraud = rng.random(base_count) < (1.0 / (1.0 + np.exp(-(intercept + risk_factors))))

    burst_count = BURST_GROUPS * BURST_SIZE
    burst_cards = rng.integers(0, CARD_COUNT, size=BURST_GROUPS).repeat(BURST_SIZE)
    burst_starts = rng.uniform(0.0, SECONDS_90_DAYS - 7200.0, size=BURST_GROUPS)
    burst_offsets = np.stack([np.r_[0.0, np.cumsum(rng.integers(35, 150, size=BURST_SIZE - 1))] for _ in range(BURST_GROUPS)])
    burst_dt = (burst_starts[:, None] + burst_offsets).reshape(-1)
    burst_amount = np.empty(burst_count, dtype=float)
    for group in range(BURST_GROUPS):
        rows = slice(group * BURST_SIZE, (group + 1) * BURST_SIZE)
        card_mean = np.exp(card_log_mean[burst_cards[rows][0]])
        burst_amount[rows.start:rows.start + 5] = rng.uniform(1.0, 12.0, size=5)
        burst_amount[rows.start + 5:rows.stop] = np.clip(card_mean * rng.uniform(4.0, 9.0, size=3), 250.0, 12_000.0)
    burst_domains = rng.choice(SUSPICIOUS_DOMAINS, size=burst_count)
    burst_devices = np.array([f"ring_{idx % RING_DEVICE_COUNT}" for idx in range(BURST_GROUPS)]).repeat(BURST_SIZE)
    burst_ips = np.array([f"203.0.{idx % 110}.0/24" for idx in range(BURST_GROUPS)]).repeat(BURST_SIZE)
    burst_addr1 = card_home_country[burst_cards]
    burst_addr2 = np.where(rng.random(burst_count) < 0.82, np.where(burst_addr1 == 1, 4, 1), burst_addr1)
    burst_fraud = np.ones(burst_count, dtype=int)

    dt = np.concatenate([base_dt, burst_dt])
    amount = np.concatenate([base_amount, burst_amount])
    card_idx = np.concatenate([base_cards, burst_cards])
    domain = np.concatenate([domains, burst_domains])
    device = np.concatenate([devices, burst_devices])
    ip = np.concatenate([ips, burst_ips])
    country1 = np.concatenate([addr1, burst_addr1])
    country2 = np.concatenate([addr2, burst_addr2])
    fraud = np.concatenate([is_fraud.astype(int), burst_fraud])

    drift_start = SECONDS_90_DAYS * 75.0 / 90.0
    drift_mask = dt >= drift_start
    drift_progress = np.clip((dt[drift_mask] - drift_start) / (SECONDS_90_DAYS - drift_start), 0.0, 1.0)
    amount[drift_mask] *= 1.0 + 0.35 * drift_progress
    amount = np.clip(amount, 1.0, 25_000.0)

    extra_cross = drift_mask & (rng.random(len(dt)) < 0.11 * np.r_[np.zeros(base_count), np.ones(burst_count)] * np.where(drift_mask, 1.0, 0.0))
    country2[extra_cross] = np.where(country1[extra_cross] == 1, 6, 1)
    drift_domain_rows = np.flatnonzero(drift_mask & (rng.random(len(dt)) < 0.12))
    domain[drift_domain_rows] = rng.choice(DRIFT_DOMAINS, size=len(drift_domain_rows))
    drift_device_rows = np.flatnonzero(drift_mask & (rng.random(len(dt)) < 0.035))
    device[drift_device_rows] = np.array([f"driftdev_{idx}" for idx in drift_device_rows])

    order = np.argsort(dt, kind="mergesort")
    df = pd.DataFrame({
        "TransactionID": [f"T{idx:07d}" for idx in range(1, TOTAL_TRANSACTIONS + 1)],
        "TransactionDT": dt[order].astype(float),
        "TransactionAmt": amount[order],
        "ProductCD": np.where(rng.random(TOTAL_TRANSACTIONS) < 0.78, "W", "C")[order],
        "card1": (10_000 + card_idx[order]).astype(str),
        "card2": rng.integers(100, 999, size=TOTAL_TRANSACTIONS)[order],
        "card3": rng.integers(100, 199, size=TOTAL_TRANSACTIONS)[order],
        "card5": rng.integers(100, 999, size=TOTAL_TRANSACTIONS)[order],
        "addr1": country1[order].astype(int),
        "addr2": country2[order].astype(int),
        "P_emaildomain": domain[order],
        "DeviceType": rng.choice(np.array(["desktop", "mobile"]), size=TOTAL_TRANSACTIONS, p=[0.45, 0.55])[order],
        "DeviceInfo": device[order],
        "ip_subnet": ip[order],
        "isFraud": fraud[order].astype(int),
    })
    df.to_csv(path, index=False)
    return df


def load_transactions(path: Path = TRANSACTION_FILE) -> pd.DataFrame:
    if not path.exists():
        return generate_transactions(path)
    df = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"transaction file is missing IEEE-CIS columns: {', '.join(missing)}")
    return df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)


def make_temporal_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    train_end = int(len(ordered) * 0.70)
    validation_end = int(len(ordered) * 0.85)
    return ordered.iloc[:train_end], ordered.iloc[train_end:validation_end], ordered.iloc[validation_end:]


if __name__ == "__main__":
    frame = load_transactions()
    train, validation, test = make_temporal_splits(frame)
    print({
        "rows": int(len(frame)),
        "fraud_rate": round(float(frame["isFraud"].mean()), 6),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "last_15d_fraud_rate": round(float(frame.tail(int(len(frame) * 0.15))["isFraud"].mean()), 6),
    })
