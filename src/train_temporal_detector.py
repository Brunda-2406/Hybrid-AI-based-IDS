"""
Phase 4 — train the deployable detector bundle used by the real-time
platform (realtime_platform.py).

Protocol (same as evaluate_generalization.py, single dataset):
    fit weights  : normal rows, days [0, 32)
    calibrate    : clean normal week, days [32, 40)  -> alert threshold
    tune         : percentile chosen by F1 on the DEV window of Generator A
    never touched: TEST window and Generator B

Saves models/cloud_log_temporal_detector.joblib (excluded from the repo
like the other model files — regenerate with this script) and a small
JSON report.

Run:  python train_temporal_detector.py [--users 300] [--seed 42] [--feature-set temporal]
"""
import argparse
import json
import warnings

import joblib
import numpy as np

from config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from detector_v2 import (AutoencoderDetector, DetectorBundle, attack_context_mask, best_percentile,
                         calibrated_threshold, evaluate_flags)
from generate_cloud_logs_v2 import DEFAULT_ATTACK_RATE, build_paired_datasets, window_masks
from temporal_features import build_feature_frame, compute_window_counts, fit_baselines

warnings.filterwarnings("ignore")
BUNDLE_PATH = MODELS_DIR / "cloud_log_temporal_detector.joblib"


def train_bundle(n_users=300, n_days=60, rate=DEFAULT_ATTACK_RATE, seed=RANDOM_SEED, feature_set="temporal",
                 score_mode="topk", verbose=True):
    users, dfs = build_paired_datasets(n_users, n_days, rate, seed)
    A = dfs["A"]
    m = window_masks(A)
    bl = fit_baselines(A[m["train"]])
    X = build_feature_frame(A, bl, feature_set, compute_window_counts(A))
    train_X = X[m["fit"]]
    det = AutoencoderDetector(seed=seed, score_mode=score_mode).fit(train_X.sample(min(100_000, len(train_X)), random_state=seed))
    err = det.score(X)
    y = A["is_anomalous"].values.astype(bool)
    ctx = attack_context_mask(A)
    pct, thr = best_percentile(err[m["dev"]], y[m["dev"]], err[m["calib"]], ignore=ctx[m["dev"]])

    res = {}
    for fam, df in dfs.items():  # reported for information; B was NOT used for any choice above
        mk = window_masks(df)["test"]
        d = df[mk].reset_index(drop=True)
        Xf = X if fam == "A" else build_feature_frame(df, bl, feature_set, compute_window_counts(df))
        e = err if fam == "A" else det.score(Xf)
        res[f"test_generator_{fam}"] = evaluate_flags(d, e[mk] > thr, attack_context_mask(df)[mk])["overall"]

    bundle = DetectorBundle(det, bl, feature_set, float(thr), float(pct), meta={
        "n_users": n_users, "n_days": n_days, "attack_rate": rate, "seed": seed, "score_mode": score_mode,
        "trained_on": "normal behaviour only; threshold tuned on Generator A dev window"})
    joblib.dump(bundle, BUNDLE_PATH)
    report = {"feature_set": feature_set, "percentile": pct, "threshold": float(thr), **res}
    (REPORTS_DIR / "temporal_detector_training.json").write_text(json.dumps(report, indent=2, default=float))
    if verbose:
        print(f"saved {BUNDLE_PATH}\npercentile={pct} threshold={thr:.3f}")
        for k, v in res.items():
            print(k, {a: round(b, 3) for a, b in v.items()})
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--rate", type=float, default=DEFAULT_ATTACK_RATE)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--feature-set", choices=["single", "temporal"], default="temporal")
    ap.add_argument("--score-mode", choices=["mean", "topk"], default="topk")
    a = ap.parse_args()
    train_bundle(a.users, a.days, a.rate, a.seed, a.feature_set, a.score_mode)
