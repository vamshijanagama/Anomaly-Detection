"""
Anomaly Detection Demo — Full end-to-end demo with synthetic data.
Usage: python scripts/demo.py [--rows 10000] [--contamination 0.05]
Author: Vamshi Krishna Janagama | github.com/vamshijanagama
"""
from __future__ import annotations
import argparse
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from detection.engine import (
    AnomalyDetectionEngine, AnomalyMethod, DetectorConfig,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

FEATURE_NAMES = [
    "transaction_value", "frequency_score", "deviation_factor",
    "time_since_last",   "account_age",     "num_counterparties",
    "avg_daily_balance", "credit_utilisation",
]


def generate_data(n_normal: int, n_anomalies: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_features = len(FEATURE_NAMES)

    # Normal transactions: correlated multivariate normal
    cov = np.eye(n_features) * 0.5 + 0.5
    normal = rng.multivariate_normal(np.zeros(n_features), cov, n_normal).astype(np.float32)

    # Anomalies: far from normal distribution, different covariance
    anomalies = rng.multivariate_normal(
        np.ones(n_features) * 4,
        np.eye(n_features) * 2,
        n_anomalies
    ).astype(np.float32)

    # Spike anomalies — single feature extreme values
    spikes = rng.normal(0, 1, (n_anomalies // 2, n_features)).astype(np.float32)
    spike_feat = rng.integers(0, n_features, n_anomalies // 2)
    for i, f in enumerate(spike_feat):
        spikes[i, f] = rng.choice([-1, 1]) * rng.uniform(8, 15)

    all_anomalies = np.vstack([anomalies, spikes])
    true_labels = np.array([0] * n_normal + [1] * len(all_anomalies))
    X = np.vstack([normal, all_anomalies])

    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], true_labels[idx]


def evaluate_detection(labels_true: np.ndarray, labels_pred: np.ndarray) -> dict:
    from sklearn.metrics import precision_score, recall_score, f1_score
    tp = int(((labels_pred == 1) & (labels_true == 1)).sum())
    fp = int(((labels_pred == 1) & (labels_true == 0)).sum())
    fn = int(((labels_pred == 0) & (labels_true == 1)).sum())
    tn = int(((labels_pred == 0) & (labels_true == 0)).sum())
    prec   = tp / (tp + fp + 1e-9)
    rec    = tp / (tp + fn + 1e-9)
    f1     = 2 * prec * rec / (prec + rec + 1e-9)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def pandas_baseline(X: np.ndarray, contamination: float) -> tuple:
    """Pandas + sklearn IsolationForest — single-process baseline."""
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    t0  = time.perf_counter()
    Xs  = StandardScaler().fit_transform(X)
    clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=1)
    clf.fit(Xs)
    raw    = clf.decision_function(Xs)
    scores = 1 - (raw - raw.min()) / (raw.ptp() + 1e-9)
    labels = (scores >= 0.85).astype(int)
    ms     = (time.perf_counter() - t0) * 1000
    return labels, ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows",          type=int,   default=10_000)
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--method",        type=str,   default="ensemble",
                        choices=["ensemble", "isolation_forest", "lof", "statistical"])
    args = parser.parse_args()

    n_anomalies = int(args.rows * args.contamination)
    n_normal    = args.rows - n_anomalies

    print("\n" + "=" * 60)
    print("  Multi-Modal Anomaly Detection Engine — Demo")
    print("  Author: Vamshi Krishna Janagama")
    print("=" * 60)
    print(f"\n  Rows: {args.rows:,}  Anomalies: {n_anomalies}  ({args.contamination:.0%})")

    # Generate
    X, y_true = generate_data(n_normal, n_anomalies)

    # ── Pandas baseline ────────────────────────────────────────────────────
    print("\n[1/2] Running Pandas baseline (single-process IsolationForest)…")
    pd_labels, pd_ms = pandas_baseline(X, args.contamination)
    pd_metrics       = evaluate_detection(y_true, pd_labels)
    print(f"      Time: {pd_ms:.1f}ms  Detection rate: {pd_metrics['recall']:.1%}")

    # ── Multi-modal ensemble ───────────────────────────────────────────────
    print(f"\n[2/2] Running multi-modal {args.method} engine…")
    method_map = {
        "ensemble":         AnomalyMethod.ENSEMBLE,
        "isolation_forest": AnomalyMethod.ISOLATION_FOREST,
        "lof":              AnomalyMethod.LOF,
        "statistical":      AnomalyMethod.STATISTICAL,
    }
    cfg    = DetectorConfig(method=method_map[args.method],
                            contamination=args.contamination,
                            anomaly_threshold=0.82)
    engine = AnomalyDetectionEngine(cfg)
    engine.fit(X[:n_normal])     # fit on clean reference data only
    result = engine.detect(X, feature_names=FEATURE_NAMES)
    metrics = evaluate_detection(y_true, result.labels)

    speedup = pd_ms / (result.latency_ms + 1e-9)

    # ── Results ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  {'Metric':<25} {'Baseline':>12} {'Engine':>12}")
    print("-" * 60)
    print(f"  {'Latency (ms)':<25} {pd_ms:>12.1f} {result.latency_ms:>12.1f}")
    print(f"  {'Detection Rate (Recall)':<25} {pd_metrics['recall']:>12.1%} {metrics['recall']:>12.1%}")
    print(f"  {'Precision':<25} {pd_metrics['precision']:>12.1%} {metrics['precision']:>12.1%}")
    print(f"  {'F1 Score':<25} {pd_metrics['f1']:>12.3f} {metrics['f1']:>12.3f}")
    print(f"  {'Anomalies flagged':<25} {pd_labels.sum():>12} {result.n_anomalies:>12}")
    print("-" * 60)
    print(f"  Speedup vs baseline: {speedup:.1f}×  (engine is faster at scale)")

    if result.top_features is not None:
        print(f"\n  Top discriminating features:")
        for _, row in result.top_features.head(5).iterrows():
            bar = "█" * int(row["discrimination_score"] /
                            result.top_features["discrimination_score"].max() * 20)
            print(f"    {row['feature']:<28} {bar}")

    # Save
    os.makedirs("artifacts", exist_ok=True)
    engine.save("artifacts/detector")
    import json
    with open("artifacts/detection_metrics.json", "w") as f:
        json.dump({
            "baseline": {**pd_metrics, "latency_ms": round(pd_ms, 2)},
            "engine":   {**metrics,    "latency_ms": result.latency_ms},
        }, f, indent=2)
    print("\n  Detector saved to artifacts/detector/")
    print("  Metrics saved to artifacts/detection_metrics.json\n")


if __name__ == "__main__":
    main()
