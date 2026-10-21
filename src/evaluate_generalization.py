"""
Phase 4 / Improvements 1-3 — does the detector hold up on attack
behaviour it was not developed against?

For every seed, the same normal behaviour is combined with attacks from
Generator A (development) and Generator B (held-out), producing a paired
pair of datasets. Then, for feature sets {single, temporal}:

  AUTOENCODER (normal-only):
      fit on TRAIN normal rows
      for tune_gen in {A, B}:
          choose the alert percentile on the DEV window of tune_gen
          for eval_gen in {A, B}:
              evaluate on the TEST window of eval_gen with that frozen threshold
      => the A->A cell is "in-distribution"; A->B is the held-out claim.
         B->B shows the ceiling when you DO tune on that generator.

  SUPERVISED BASELINE (HistGradientBoosting, trained on labelled attacks):
      train on TRAIN normal + DEV window of train_gen, evaluate on TEST of
      each generator. Included because a supervised model is the case
      where train/test generator separation matters most.

Outputs (reports/):
  generalization_matrix.csv, generalization_summary.csv,
  generalization_per_variant.csv, generalization_per_variant_summary.csv

Run:  python evaluate_generalization.py [--seeds 5] [--users 300] [--rate 0.03]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from config import REPORTS_DIR
from detector_v2 import (AutoencoderDetector, attack_context_mask, best_percentile,                          evaluate_flags, type_attribution_accuracy)
from generate_cloud_logs_v2 import build_paired_datasets, window_masks
from temporal_features import build_feature_frame, compute_window_counts, fit_baselines

warnings.filterwarnings("ignore")
FEATURE_SETS = ("single", "temporal")
TRAIN_SAMPLE = 100_000


def run_seed(seed, n_users, n_days, rate, score_mode="mean"):
    _, dfs = build_paired_datasets(n_users, n_days, rate, seed)
    masks = {g: window_masks(d) for g, d in dfs.items()}
    # Train rows are identical in both datasets (attacks only start after the train window).
    bl = fit_baselines(dfs["A"][masks["A"]["train"]])
    windows = {g: compute_window_counts(d) for g, d in dfs.items()}
    ctx = {g: attack_context_mask(d) for g, d in dfs.items()}
    rows, var_rows = [], []

    def record(base, ev_res):
        rows.append({**base, **ev_res["overall"]})
        for v in ev_res["per_variant"]:
            var_rows.append({**base, **v})

    for fs in FEATURE_SETS:
        X = {g: build_feature_frame(d, bl, fs, windows[g]) for g, d in dfs.items()}
        y = {g: d["is_anomalous"].values.astype(bool) for g, d in dfs.items()}

        # ---------------- autoencoder ----------------
        train_X = X["A"][masks["A"]["fit"]]
        det = AutoencoderDetector(seed=seed, score_mode=score_mode).fit(train_X.sample(min(TRAIN_SAMPLE, len(train_X)), random_state=seed))
        err = {g: det.score(X[g]) for g in dfs}
        for tune in ("A", "B"):
            dv = masks[tune]["dev"]
            calib_err = err["A"][masks["A"]["calib"]]          # clean normal week, identical for A and B
            pct, thr = best_percentile(err[tune][dv], y[tune][dv], calib_err, ignore=ctx[tune][dv])
            for ev in ("A", "B"):
                tm = masks[ev]["test"]
                dft = dfs[ev][tm].reset_index(drop=True)
                flagged = err[ev][tm] > thr
                res = evaluate_flags(dft, flagged, ctx[ev][tm])
                base = {"seed": seed, "detector": "autoencoder", "feature_set": fs, "tuned_on": tune,
                        "eval_on": ev, "percentile": pct}
                record(base, res)
                rows[-1]["type_attribution_acc"] = type_attribution_accuracy(det, X[ev][tm].reset_index(drop=True), dft, flagged)

        # ---------------- supervised baseline ----------------
        for tr in ("A", "B"):
            sel = (masks[tr]["train"] | masks[tr]["dev"]) & ~ctx[tr]   # same context exclusion as for the autoencoder
            clf = HistGradientBoostingClassifier(max_iter=120, class_weight="balanced", random_state=seed)
            clf.fit(X[tr][sel], y[tr][sel])
            for ev in ("A", "B"):
                tm = masks[ev]["test"]
                dft = dfs[ev][tm].reset_index(drop=True)
                flagged = clf.predict_proba(X[ev][tm])[:, 1] > 0.5
                record({"seed": seed, "detector": "supervised_hgb", "feature_set": fs, "tuned_on": tr,
                        "eval_on": ev, "percentile": np.nan}, evaluate_flags(dft, flagged, ctx[ev][tm]))
    return rows, var_rows


def summarize(matrix: pd.DataFrame, var: pd.DataFrame):
    keys = ["detector", "feature_set", "tuned_on", "eval_on"]
    cols = ["precision", "recall", "f1", "incident_recall", "fp_per_1k_normal", "context_flagged", "type_attribution_acc"]
    s = matrix.groupby(keys)[cols].agg(["mean", "std"]).round(3)
    s.columns = ["_".join(c) for c in s.columns]
    s = s.reset_index()

    # per-variant: weight by incident count across seeds
    def wavg(g):
        return pd.Series({"n_incidents": g["n_incidents"].sum(),
                          "incident_recall": np.average(g["incident_recall"], weights=g["n_incidents"])})
    vs = (var.groupby(["detector", "feature_set", "tuned_on", "eval_on", "anomaly_type", "attack_variant"])
          .apply(wavg, include_groups=False).round(3).reset_index())
    return s, vs


def print_report(s: pd.DataFrame, vs: pd.DataFrame):
    pd.set_option("display.width", 200)
    ae = s[(s.detector == "autoencoder") & (s.tuned_on == "A")]
    print("\n=== Autoencoder tuned on Generator A (mean over seeds; std in CSV) ===")
    print(ae[["feature_set", "eval_on", "precision_mean", "recall_mean", "f1_mean", "incident_recall_mean",
              "fp_per_1k_normal_mean", "context_flagged_mean", "type_attribution_acc_mean"]].to_string(index=False))
    print("\n=== Full A/B tuning matrix, F1 (rows: detector/features/tuned_on, cols: evaluated on) ===")
    print(s.pivot_table(index=["detector", "feature_set", "tuned_on"], columns="eval_on", values="f1_mean").round(3))
    print("\n=== Incident recall per variant, autoencoder tuned on A: single -> temporal ===")
    v = vs[(vs.detector == "autoencoder") & (vs.tuned_on == "A")]
    pv = v.pivot_table(index=["eval_on", "anomaly_type", "attack_variant"], columns="feature_set", values="incident_recall")
    pv["gain"] = pv["temporal"] - pv["single"]
    print(pv.round(2).to_string())


def run(seeds, n_users, n_days, rate, score_mode="mean", tag=""):
    all_rows, all_var = [], []
    for seed in range(seeds):
        print(f"seed {seed + 1}/{seeds} ...", flush=True)
        r, v = run_seed(seed, n_users, n_days, rate, score_mode)
        all_rows += r
        all_var += v
    matrix, var = pd.DataFrame(all_rows), pd.DataFrame(all_var)
    s, vs = summarize(matrix, var)
    matrix.to_csv(REPORTS_DIR / f"generalization_matrix{tag}.csv", index=False)
    s.to_csv(REPORTS_DIR / f"generalization_summary{tag}.csv", index=False)
    var.to_csv(REPORTS_DIR / f"generalization_per_variant{tag}.csv", index=False)
    vs.to_csv(REPORTS_DIR / f"generalization_per_variant_summary{tag}.csv", index=False)
    print_report(s, vs)
    return s, vs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--rate", type=float, default=0.03)
    ap.add_argument("--score-mode", choices=["mean", "topk"], default="topk")
    a = ap.parse_args()
    run(a.seeds, a.users, a.days, a.rate, a.score_mode, tag=f"_{a.score_mode}")
