# SentinelScore

SentinelScore is a Python 3.11+ real-time payment fraud and risk scoring service. It combines causal point-in-time entity velocity features stored in Redis, a LightGBM risk model with native TreeSHAP reason codes, cost-sensitive three-tier decisioning, PostgreSQL decision audit logging, and PSI drift monitoring.

## 1. Problem statement

Payment fraud is temporal and asymmetric. The label for a transaction at time `t` may only depend on events with timestamps strictly before `t`; a random train/test split lets future card velocity, device history, and email-domain outcomes leak into past rows. Static features such as amount or country miss card-testing bursts, where several small authorizations precede a high-value drain. A fixed `0.50` probability threshold also ignores the dollar asymmetry between a missed fraud, a hard decline of a legitimate customer, and a lower-cost step-up challenge. Finally, the final 15 days of the dataset deliberately shift amount, cross-border, device, and email-domain distributions, so an out-of-time test is required instead of a shuffled holdout.

## 2. Architecture

```text
                 +--------------------+
                 | issuer / PSP event |
                 +----------+---------+
                            | POST /v1/score or /v1/score/batch
                            v
                 +--------------------+     ZADD / ZREMRANGEBYSCORE / ZRANGEBYSCORE
                 | FastAPI scoring API| <--> Redis sorted-set velocity store
                 +----------+---------+     (one Lua script per transaction)
                            |
                            | causal feature vector
                            v
                 +--------------------+     pred_contrib=True
                 | LightGBM + TreeSHAP| --> probability + top-3 reason codes
                 +----------+---------+
                            |
                            | t_stepup, t_decline cost gate
                            v
              APPROVE | STEP_UP_2FA | DECLINE
                            |
                            +--> async INSERT --> PostgreSQL scoring_audit_log
                            |
                            +--> GET /v1/monitoring/drift --> PSI vs training histograms
```

Components:

- `src/dataset.py`: loads an IEEE-CIS CSV when present, otherwise deterministically generates 120,000 timestamp-ordered transactions over 90 days at a 3.2% fraud rate. The row split is 70% train, 15% validation, and 15% out-of-time test.
- `src/features.py`: offline window feature builder and Redis online updater. Both use strict `timestamp < current_timestamp` windows.
- `src/train.py`: LightGBM training, static-versus-velocity ablation, and validation-set threshold optimization under the explicit cost matrix.
- `src/main.py`: `/v1/score`, `/v1/score/batch`, `/v1/monitoring/drift`, and `/health`.
- `src/benchmark.py`: trains the model, evaluates offline metrics and cost savings, then sends live requests to the Docker service and writes `artifacts/benchmark_results.json`.
- `tests/test_sentinelscore.py`: temporal leakage, online/offline parity, burst escalation, threshold calibration, and PSI tests.

Host port mapping:

| Service | Host port | Container port |
|---|---:|---:|
| FastAPI | 8002 | 8000 |
| PostgreSQL | 5434 | 5432 |
| Redis | 6381 | 6379 |

## 3. Decision policy and cost matrix

For a predicted fraud probability `p`:

```text
p < t_stepup          -> APPROVE
t_stepup <= p < t_decline -> STEP_UP_2FA
p >= t_decline        -> DECLINE
```

Expected per-transaction dollar loss uses:

| Outcome | Fraud transaction | Legitimate transaction |
|---|---:|---:|
| APPROVE | $180.00 missed fraud | $0.00 |
| STEP_UP_2FA | $2.50 + 25% x $180.00 = $47.50 | $2.50 + 15% x $18.00 = $5.20 |
| DECLINE | $0.00 blocked fraud | $18.00 false hard decline |

`t_stepup` and `t_decline` are selected on the validation split to minimize total expected loss; the validation and out-of-time test costs are compared with a naive `p >= 0.50` decline rule.

## 4. Causal feature contract

| Feature | Window / definition |
|---|---|
| `card_tx_count_1h` | prior card transactions in `[t - 1h, t)` |
| `card_tx_count_24h` | prior card transactions in `[t - 24h, t)` |
| `card_amt_sum_24h` | prior card amount sum in `[t - 24h, t)` |
| `card_amt_zscore_7d` | current amount z-score against prior `[t - 7d, t)` population moments |
| `device_distinct_cards_24h` | distinct cards seen on the device in `[t - 24h, t)` |
| `email_domain_risk_prior` | smoothed fraud rate fitted only on the training split |
| `hour_of_day_sin`, `hour_of_day_cos` | cyclical time encoding |
| `is_cross_border` | card country differs from merchant country |
| `amt_log` | `log1p(TransactionAmt)` |

Equal-timestamp transactions are excluded from each other's history in both the offline builder and the Redis Lua script. The online script performs pruning, reads, and insertion atomically so concurrent calls for one card cannot observe a partially updated window.

## 5. Measured results

All numeric tables below are generated from `artifacts/benchmark_results.json` produced by `python -m src.benchmark` against the Docker service on `http://localhost:8002`. Measured run: generated at `2026-12-07T05:57:07.752124+00:00`, model version `sscore-lgbm-a3a35ae51711`, benchmark run ID `777ab301bc40`.

### 5.1 Offline static versus causal velocity ablation, out-of-time test

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR | Recall @ 3% FPR | Test rows |
|---|---:|---:|---:|---:|---:|
| Static features | 0.7227 | 0.8589 | 0.6933 | 0.7167 | 18000 |
| Causal velocity features | 0.7522 | 0.8697 | 0.7183 | 0.7387 | 18000 |

### 5.2 Cost-matrix savings

| Split | t_stepup | t_decline | Optimized loss / 10k | Naive 0.50 loss / 10k | Savings / 10k | Savings % |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 0.0500 | 0.1200 | $16179.44 | $16850.00 | $670.56 | 3.98% |
| Out-of-time test | 0.0500 | 0.1200 | $19145.61 | $23740.00 | $4594.39 | 19.35% |

### 5.3 Live served sample and HTTP latency by concurrency tier

Live served sample, 1,000 requests at each of concurrency 1, 10, and 25:

| Live requests | Fraud count | PR-AUC | ROC-AUC | Recall @ 1% FPR | Recall @ 3% FPR | Optimized loss / 10k | Naive loss / 10k | Savings / 10k | Savings % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3000 | 99 | 0.7564 | 0.8762 | 0.6970 | 0.7576 | $22175.00 | $37800.00 | $15625.00 | 41.34% |

| Concurrency | Requests | Throughput req/s | HTTP P50 ms | HTTP P95 ms | HTTP P99 ms | Model inference P50 ms | Model inference P95 ms | Model inference P99 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1000 | 212.62 | 4.240 | 5.427 | 5.937 | 0.867 | 1.284 | 1.519 |
| 10 | 1000 | 340.04 | 26.157 | 32.031 | 100.581 | 0.793 | 1.254 | 1.621 |
| 25 | 1000 | 288.94 | 60.276 | 210.091 | 304.250 | 0.822 | 1.604 | 1.989 |

### 5.4 Post-benchmark drift monitor

| Status | Score PSI | Score status | Max covariate | Max covariate PSI | Overall PSI | Audited rows |
|---|---:|---|---|---:|---:|---:|
| DRIFT_ALERT | 0.0758 | STABLE | card_amt_zscore_7d | 3.0693 | 3.0693 | 3065 |

## 6. Design trade-offs and rejected alternatives

- **Exact Redis sorted sets versus approximate sketches.** HyperLogLog and Count-Min Sketch would reduce memory for cardinality and counts, but they cannot return exact 24-hour amount sums or exact 7-day z-score moments. Fraud decisions here depend on exact dollar exposure, so the implementation uses sorted sets with TTLs and a single atomic Lua update. The accepted cost is higher Redis memory for hot entities.
- **Native C++ `pred_contrib=True` versus KernelSHAP.** KernelSHAP is model-agnostic but requires background samples and many model evaluations per explanation. LightGBM's native TreeSHAP computes exact tree-path contributions in the same low-latency prediction call, so reason codes add no second model pass.
- **Strict temporal split versus stratified K-fold.** K-fold preserves class balance but mixes future and past transactions, which leaks velocity and target encodings. The implementation uses first 70% train, next 15% validation for thresholds, and final 15% out-of-time test.
- **PostgreSQL audit table versus an append-only event bus.** A relational audit table supports SQL drift queries, retention jobs, and operational recovery with `pg_dump`; an external broker would add another system to keep consistent with scoring responses.

## 7. Known limitations and failure modes

- **Cold-start entities.** A new card or device has zero history, so all velocity features start at zero; the model falls back to static amount, time, geography, and email-domain priors.
- **Slow-drip fraud.** Fraud spread below the 1-hour and 24-hour windows can evade velocity counts; longer windows or session graphs would be needed.
- **Out-of-order events.** Redis state is causal by event timestamp, not arrival time. A very late event is inserted correctly, but feature serving assumes event-time is close to processing time.
- **Concept drift.** Holiday traffic, new BIN ranges, or merchant-category mix can shift PSI above 0.20. The monitor detects the shift, but retraining and threshold recalibration remain operator decisions.
- **Redis memory growth.** Sorted-set keys are pruned by event time and given TTLs, but a large burst of unique entities still creates many keys; capacity and eviction policy must be monitored.
- **Asynchronous audit loss.** Audit inserts are off the request path. A process crash can lose the small set of tasks still in flight.
- **Synthetic data.** If `data/train_transaction.csv` is absent, the generator creates a deterministic IEEE-CIS-like dataset. It models the required fraud typologies but is not a substitute for a production transaction extract.

## 8. Quickstart

With Python dependencies installed from `requirements.txt`:

```bash
docker compose up -d
pytest
python -m src.benchmark
```

The benchmark writes `artifacts/benchmark_results.json`. The FastAPI root serves a responsive decision console that scores requests against the loaded model and reads live dependency health and PSI drift data. The console does not generate browser-side scores. For a separately hosted UI, set `CORS_ORIGINS` to its exact origin; same-origin deployment needs no CORS setting. The scoring endpoints are:

```text
POST /v1/score
POST /v1/score/batch
GET  /v1/monitoring/drift
GET  /health
```
