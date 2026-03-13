"""
detect_anomalies.py
--------------------
Applies four anomaly-detection methods to the simulated prmon time-series:

  1. Z-score          – simple parametric, assumes approximate normality
  2. IQR fence        – non-parametric, robust to non-Gaussian tails
  3. Isolation Forest – ML ensemble; no distributional assumption; handles
                        multivariate data naturally
  4. CUSUM            – sequential change-point detector; catches sustained
                        shifts that Z-score and IQR may rate-limit

Each method is evaluated against ground-truth labels with precision, recall,
and F1.  Results are saved to results/metrics.json for the report.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score

DATA_DIR    = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ── data loading ──────────────────────────────────────────────────────────────

def load_scenario(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    records = []
    with open(DATA_DIR / f"{name}.jsonl") as f:
        for line in f:
            records.append(json.loads(line))
    df = pd.DataFrame(records)
    labels = np.load(DATA_DIR / f"{name}_labels.npy")
    return df, labels


# ── detectors ────────────────────────────────────────────────────────────────

def zscore_detector(series: np.ndarray, threshold=3.0) -> np.ndarray:
    mu, sigma = series.mean(), series.std(ddof=1)
    z = np.abs((series - mu) / (sigma + 1e-9))
    return z > threshold


def iqr_detector(series: np.ndarray, k=2.5) -> np.ndarray:
    q1, q3 = np.percentile(series, 25), np.percentile(series, 75)
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


def isolation_forest_detector(df: pd.DataFrame,
                               features: list[str],
                               contamination=0.08) -> np.ndarray:
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    clf = IsolationForest(n_estimators=200,
                          contamination=contamination,
                          random_state=42)
    pred = clf.fit_predict(X_scaled)   # -1 = anomaly, 1 = normal
    return pred == -1


def cusum_detector(series: np.ndarray,
                   k_sigma=1.0, h_sigma=5.0) -> np.ndarray:
    """
    CUSUM for upward shifts.
    k  = allowance (slack) = k_sigma * sigma
    h  = decision threshold = h_sigma * sigma
    Returns boolean array of points flagged as anomalous (i.e., within a
    detected run after the change-point).
    """
    mu    = series.mean()
    sigma = series.std(ddof=1) + 1e-9
    k     = k_sigma * sigma
    h     = h_sigma * sigma

    S     = np.zeros(len(series))
    flags = np.zeros(len(series), dtype=bool)
    in_alarm = False
    alarm_start = 0

    for i in range(1, len(series)):
        S[i] = max(0, S[i-1] + (series[i] - mu) - k)
        if S[i] > h:
            if not in_alarm:
                in_alarm    = True
                alarm_start = i
            flags[alarm_start:i+1] = True
        else:
            in_alarm = False

    return flags


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate(pred: np.ndarray, truth: np.ndarray, name: str) -> dict:
    p  = precision_score(truth, pred, zero_division=0)
    r  = recall_score(truth, pred, zero_division=0)
    f1 = f1_score(truth, pred, zero_division=0)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    print(f"    {name:20s}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}  "
          f"TP={tp}  FP={fp}  FN={fn}")
    return {"method": name, "precision": p, "recall": r, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


# ── per-scenario pipeline ─────────────────────────────────────────────────────

FEATURES_IF = ["pss", "nthreads", "utime", "stime", "vmem"]

SCENARIO_CONFIGS = {
    "baseline":     {"primary": "pss"},
    "mem_spike":    {"primary": "pss"},
    "thread_surge": {"primary": "nthreads"},
    "combined":     {"primary": "pss"},   # IF handles both signals
}

all_results = {}

for scenario, cfg in SCENARIO_CONFIGS.items():
    print(f"\n{'='*60}")
    print(f"Scenario: {scenario}")
    df, labels = load_scenario(scenario)
    primary = df[cfg["primary"]].values.astype(float)

    metrics = []
    metrics.append(evaluate(zscore_detector(primary),          labels, "Z-score"))
    metrics.append(evaluate(iqr_detector(primary),             labels, "IQR fence"))
    metrics.append(evaluate(isolation_forest_detector(df, FEATURES_IF), labels, "Isolation Forest"))
    metrics.append(evaluate(cusum_detector(primary),           labels, "CUSUM"))

    # Save predictions for plotting
    preds = {
        "zscore":   zscore_detector(primary).tolist(),
        "iqr":      iqr_detector(primary).tolist(),
        "iforest":  isolation_forest_detector(df, FEATURES_IF).tolist(),
        "cusum":    cusum_detector(primary).tolist(),
    }
    np.save(RESULTS_DIR / f"{scenario}_preds.npy",
            {k: np.array(v) for k, v in preds.items()},
            allow_pickle=True)

    all_results[scenario] = {"metrics": metrics, "preds_saved": True}

# Persist metrics
with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump(all_results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/metrics.json")
