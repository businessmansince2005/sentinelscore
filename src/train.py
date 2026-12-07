from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.dataset import load_transactions, make_temporal_splits
from src.features import FEATURE_NAMES, STATIC_FEATURE_NAMES, build_offline_features, histogram_distribution

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_FILE = ARTIFACT_DIR / "model.lgb"
METADATA_FILE = ARTIFACT_DIR / "metadata.json"

COST_MATRIX = {
    "missed_fraud_usd": 180.00,
    "false_hard_decline_usd": 18.00,
    "step_up_2fa_usd": 2.50,
    "fraud_blocked_by_step_up": 0.75,
    "legitimate_friction_resolved_by_step_up": 0.85,
}
NAIVE_THRESHOLD = 0.50
MODEL_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 80,
    "learning_rate": 0.075,
    "num_leaves": 31,
    "max_depth": 8,
    "min_child_samples": 100,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.2,
    "reg_lambda": 2.0,
    "random_state": 7,
    "n_jobs": -1,
    "verbosity": -1,
}


def fit_email_domain_prior(train: pd.DataFrame) -> dict[str, float]:
    global_rate = float(train["isFraud"].mean())
    grouped = train.groupby(train["P_emaildomain"].fillna("unknown").str.lower())["isFraud"].agg(["sum", "count"])
    prior = {
        str(domain): float((row["sum"] + 20.0 * global_rate) / (row["count"] + 20.0))
        for domain, row in grouped.iterrows()
    }
    prior["__global__"] = global_rate
    return prior


def make_model(parameters: dict[str, Any] | None = None) -> lgb.LGBMClassifier:
    params = {**MODEL_PARAMS, **(parameters or {})}
    return lgb.LGBMClassifier(**params)


def recall_at_fpr(y_true: np.ndarray, score: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, score)
    eligible = fpr <= target_fpr
    if not np.any(eligible):
        return 0.0
    return float(np.max(tpr[eligible]))


def classification_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, probability, 0.01),
        "recall_at_3pct_fpr": recall_at_fpr(y_true, probability, 0.03),
        "fraud_count": int(np.sum(y_true == 1)),
        "transaction_count": int(len(y_true)),
    }


def action_cost_per_transaction(is_fraud: np.ndarray, decision: np.ndarray) -> np.ndarray:
    # STEP_UP pays the challenge plus the residual fraud loss; 15% of legitimate
    # step-ups fall back to the hard-decline customer-loss path.
    fraud_step_cost = COST_MATRIX["step_up_2fa_usd"] + (1.0 - COST_MATRIX["fraud_blocked_by_step_up"]) * COST_MATRIX["missed_fraud_usd"]
    legitimate_step_cost = COST_MATRIX["step_up_2fa_usd"] + (1.0 - COST_MATRIX["legitimate_friction_resolved_by_step_up"]) * COST_MATRIX["false_hard_decline_usd"]
    fraud_cost = np.where(
        decision == "DECLINE",
        0.0,
        np.where(decision == "STEP_UP_2FA", fraud_step_cost, COST_MATRIX["missed_fraud_usd"]),
    )
    legitimate_cost = np.where(
        decision == "DECLINE",
        COST_MATRIX["false_hard_decline_usd"],
        np.where(decision == "STEP_UP_2FA", legitimate_step_cost, 0.0),
    )
    return np.where(is_fraud == 1, fraud_cost, legitimate_cost)


def decisions_for_scores(probability: np.ndarray, t_stepup: float, t_decline: float) -> np.ndarray:
    return np.where(
        probability < t_stepup,
        "APPROVE",
        np.where(probability >= t_decline, "DECLINE", "STEP_UP_2FA"),
    )


def expected_loss_per_10k(y_true: np.ndarray, probability: np.ndarray, t_stepup: float, t_decline: float) -> float:
    decision = decisions_for_scores(probability, t_stepup, t_decline)
    return float(np.sum(action_cost_per_transaction(y_true, decision)) / len(y_true) * 10_000.0)


def naive_expected_loss_per_10k(y_true: np.ndarray, probability: np.ndarray) -> float:
    decision = np.where(probability >= NAIVE_THRESHOLD, "DECLINE", "APPROVE")
    return float(np.sum(action_cost_per_transaction(y_true, decision)) / len(y_true) * 10_000.0)


def optimize_thresholds(y_true: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    order = np.argsort(probability, kind="mergesort")
    sorted_scores = probability[order]
    sorted_fraud = y_true[order].astype(float)
    prefix_fraud = np.concatenate(([0.0], np.cumsum(sorted_fraud)))
    prefix_legitimate = np.concatenate(([0.0], np.cumsum(1.0 - sorted_fraud)))
    total_legitimate = prefix_legitimate[-1]

    candidates = np.unique(np.concatenate([
        np.quantile(probability, np.linspace(0.0, 1.0, 161)),
        np.quantile(probability, np.linspace(0.80, 1.0, 121)),
        np.linspace(0.0, 1.0, 201),
        np.array([0.0, NAIVE_THRESHOLD, np.nextafter(NAIVE_THRESHOLD, 0.0), np.nextafter(NAIVE_THRESHOLD, 1.0), 1.000001]),
    ]))
    cuts = np.searchsorted(sorted_scores, candidates, side="left")

    best_loss = float("inf")
    best_stepup = float(candidates[0])
    best_decline = float(candidates[-1])
    fraud_step_cost = COST_MATRIX["step_up_2fa_usd"] + (1.0 - COST_MATRIX["fraud_blocked_by_step_up"]) * COST_MATRIX["missed_fraud_usd"]
    legitimate_step_cost = COST_MATRIX["step_up_2fa_usd"] + (1.0 - COST_MATRIX["legitimate_friction_resolved_by_step_up"]) * COST_MATRIX["false_hard_decline_usd"]

    for i in range(len(candidates)):
        left_fraud = prefix_fraud[cuts[i]]
        for j in range(i + 1, len(candidates)):
            step_fraud = prefix_fraud[cuts[j]] - left_fraud
            step_legitimate = prefix_legitimate[cuts[j]] - prefix_legitimate[cuts[i]]
            decline_legitimate = total_legitimate - prefix_legitimate[cuts[j]]
            loss = (
                COST_MATRIX["missed_fraud_usd"] * left_fraud
                + fraud_step_cost * step_fraud
                + legitimate_step_cost * step_legitimate
                + COST_MATRIX["false_hard_decline_usd"] * decline_legitimate
            )
            if loss < best_loss:
                best_loss = float(loss)
                best_stepup = float(candidates[i])
                best_decline = float(candidates[j])

    optimized = best_loss / len(y_true) * 10_000.0
    naive = naive_expected_loss_per_10k(y_true, probability)
    return {
        "t_stepup": best_stepup,
        "t_decline": best_decline,
        "expected_loss_per_10k": optimized,
        "naive_050_expected_loss_per_10k": naive,
        "loss_reduction_usd_per_10k": naive - optimized,
        "loss_reduction_pct": (naive - optimized) / naive * 100.0 if naive else 0.0,
    }


def train_model(artifact_dir: Path | None = None) -> dict[str, Any]:
    artifacts = artifact_dir or ARTIFACT_DIR
    artifacts.mkdir(parents=True, exist_ok=True)
    frame = load_transactions()
    train, validation, test = make_temporal_splits(frame)
    email_prior = fit_email_domain_prior(train)

    feature_frames = {
        "train": build_offline_features(train, email_prior),
        "validation": build_offline_features(validation, email_prior),
        "test": build_offline_features(test, email_prior),
    }
    labels = {name: split["isFraud"].to_numpy(dtype=int) for name, split in [("train", train), ("validation", validation), ("test", test)]}

    velocity_model = make_model()
    velocity_model.fit(feature_frames["train"][FEATURE_NAMES], labels["train"])
    static_model = make_model({"n_estimators": 70})
    static_model.fit(feature_frames["train"][STATIC_FEATURE_NAMES], labels["train"])

    velocity_probability = {
        name: velocity_model.predict_proba(feature_frames[name][FEATURE_NAMES])[:, 1]
        for name in feature_frames
    }
    static_probability = {
        name: static_model.predict_proba(feature_frames[name][STATIC_FEATURE_NAMES])[:, 1]
        for name in feature_frames
    }

    calibration = optimize_thresholds(labels["validation"], velocity_probability["validation"])
    t_stepup = calibration["t_stepup"]
    t_decline = calibration["t_decline"]
    cost = {
        "validation": calibration,
        "test": {
            "expected_loss_per_10k": expected_loss_per_10k(labels["test"], velocity_probability["test"], t_stepup, t_decline),
            "naive_050_expected_loss_per_10k": naive_expected_loss_per_10k(labels["test"], velocity_probability["test"]),
        },
    }
    cost["test"]["loss_reduction_usd_per_10k"] = cost["test"]["naive_050_expected_loss_per_10k"] - cost["test"]["expected_loss_per_10k"]
    cost["test"]["loss_reduction_pct"] = (
        cost["test"]["loss_reduction_usd_per_10k"] / cost["test"]["naive_050_expected_loss_per_10k"] * 100.0
        if cost["test"]["naive_050_expected_loss_per_10k"]
        else 0.0
    )

    velocity_model.booster_.save_model(str(artifacts / "model.lgb"))
    version_source = json.dumps({"features": FEATURE_NAMES, "params": MODEL_PARAMS, "seed_data": "20260107"}, sort_keys=True)
    metadata = {
        "model_version": f"sscore-lgbm-{hashlib.sha256(version_source.encode()).hexdigest()[:12]}",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_names": FEATURE_NAMES,
        "static_feature_names": STATIC_FEATURE_NAMES,
        "email_domain_risk_prior": email_prior,
        "cost_matrix": COST_MATRIX,
        "naive_threshold": NAIVE_THRESHOLD,
        "t_stepup": t_stepup,
        "t_decline": t_decline,
        "dataset": {
            "rows": int(len(frame)),
            "fraud_rate": float(frame["isFraud"].mean()),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_dt_min": float(train["TransactionDT"].min()),
            "train_dt_max": float(train["TransactionDT"].max()),
            "test_dt_min": float(test["TransactionDT"].min()),
            "test_dt_max": float(test["TransactionDT"].max()),
        },
        "offline": {
            "static": {
                "validation": classification_metrics(labels["validation"], static_probability["validation"]),
                "test": classification_metrics(labels["test"], static_probability["test"]),
            },
            "velocity": {
                "train": classification_metrics(labels["train"], velocity_probability["train"]),
                "validation": classification_metrics(labels["validation"], velocity_probability["validation"]),
                "test": classification_metrics(labels["test"], velocity_probability["test"]),
            },
        },
        "cost_evaluation": cost,
        "baseline_histograms": {
            "score": histogram_distribution(velocity_probability["train"], bins=10),
            "features": {
                name: histogram_distribution(feature_frames["train"][name].to_numpy(), bins=10)
                for name in FEATURE_NAMES
            },
        },
    }
    (artifacts / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


if __name__ == "__main__":
    result = train_model()
    print(json.dumps({
        "model_version": result["model_version"],
        "t_stepup": result["t_stepup"],
        "t_decline": result["t_decline"],
        "offline": result["offline"],
        "cost_evaluation": result["cost_evaluation"],
    }, indent=2, sort_keys=True))
