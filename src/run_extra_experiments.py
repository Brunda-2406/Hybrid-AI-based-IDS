"""
Phase 3 extension — extra experiments for the cloud-log detector.

Three questions, answered with one script that reuses the project's own
feature pipeline, split, metric code and baselines (nothing existing is
modified, and nothing is written to the project's data or model files):

 1. Is the autoencoder's lead over the baselines real? Average precision
    and ROC-AUC are computed for EVERY method across 5 seeds (mean and
    std), instead of from one saved model.
 2. Was the z-score baseline handicapped? "zscore_strict" treats any
    deviation on a feature that never varies in normal training data
    (e.g. a failed login) as maximally anomalous.
 3. Do the conclusions depend on how easy the simulator made the problem?
    The logs are regenerated under harder settings, in memory only:

      baseline        the simulator exactly as used in the project
      noisy_normal    normal behaviour is noisier: 3% of logins fail (and
                      are retried), 5% of user-days come from another
                      region, file sizes are heavy-tailed, VM requests are
                      larger, and each day's hours are jittered
      subtle_attacks  attacks sit closer to normal: exfiltration is 3-8x
                      usual volume (not 15-40x) in 2-5 events, resource
                      abuse requests 3-10 instances (not 10-50) in 1-3
                      events, credential compromise has 1-2 failures
                      (not 3-7)
      hard            both of the above at once

Methods: autoencoder, zscore, zscore_strict, pca, iforest, ocsvm. All are
trained on normal training events only, scored on the same time-based test
period, and flagged with the same rule (99th percentile of training
scores). Average precision and ROC-AUC do not depend on that rule.

The autoencoder is rebuilt here with the same architecture and training
settings as train_anomaly_detector.py, but seeded AFTER the model is
built (build_autoencoder() in that file resets the TensorFlow seed to a
fixed value while building, which on some Keras versions makes every
"seed" start from the same weights).

Run from src/:

    python run_extra_experiments.py                 # full run
    python run_extra_experiments.py --quick         # 1 seed, baseline + hard only

Writes reports/extra_experiments_runs.csv (one row per run) and
reports/extra_experiments_summary.csv (mean/std per variant and method).
"""
import argparse
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score, roc_auc_score
from tensorflow import keras

import generate_cloud_logs as gen
from cloud_log_features import build_features, build_user_baselines
from config import RANDOM_SEED, REPORTS_DIR
from train_anomaly_detector import RECONSTRUCTION_ERROR_PERCENTILE, TRAIN_DAYS, evaluate_by_anomaly_type
from train_baselines import iforest_scores, ocsvm_scores, pca_scores, zscore_scores

VARIANTS = ["baseline", "noisy_normal", "subtle_attacks", "hard"]
METHODS = ["autoencoder", "zscore", "zscore_strict", "pca", "iforest", "ocsvm"]
DETERMINISTIC = {"zscore", "zscore_strict", "pca"}


# ----------------------------------------------------------------------------
# Simulator variants (in-memory only; the project's generator is patched for
# the duration of one generate_logs() call and then restored)
# ----------------------------------------------------------------------------

def make_noisy_normal(orig_fn):
    def noisy(user, day, rng):
        rows = orig_fn(user, day, rng)
        shift = timedelta(hours=int(rng.normal(0, 2)))
        travel_region = rng.choice(gen.REGIONS) if rng.uniform() < 0.05 else None
        extra = []
        for row in rows:
            row["timestamp"] = row["timestamp"] + shift
            if travel_region is not None:
                row["source_region"] = travel_region
            if row["event_type"] == gen.EventType.FILE_ACCESS and pd.notna(row.get("bytes_transferred")):
                row["bytes_transferred"] = row["bytes_transferred"] * float(rng.lognormal(0, 0.5))
            if row["event_type"] == gen.EventType.VM_CREATE and pd.notna(row.get("instance_count")):
                row["instance_count"] = int(row["instance_count"] + rng.poisson(2))
            if row["event_type"] == gen.EventType.LOGIN and rng.uniform() < 0.03:
                retry = dict(row)
                row["outcome"] = "failure"                      # mistyped password...
                retry["timestamp"] = row["timestamp"] + timedelta(minutes=1)
                retry["outcome"] = "success"                    # ...then a successful retry
                extra.append(retry)
        return rows + extra
    return noisy


def subtle_credential(user, day, rng):
    foreign = rng.choice([r for r in gen.REGIONS if r != user.home_region])
    odd = [h for h in range(24) if not (user.typical_login_hour_start - 2 <= h <= user.typical_login_hour_end + 2)]
    base = day.replace(hour=int(rng.choice(odd)), minute=int(rng.uniform(0, 59)))
    n_fail = int(rng.randint(1, 3))
    rows = []
    for i in range(n_fail + 1):
        row = gen._base_row(user, base + timedelta(seconds=i * 20), gen.EventType.LOGIN)
        row["source_region"] = foreign
        row["outcome"] = "failure" if i < n_fail else "success"
        row["is_anomalous"] = True
        row["anomaly_type"] = gen.AnomalyType.CREDENTIAL_COMPROMISE.value
        rows.append(row)
    return rows


def subtle_exfiltration(user, day, rng):
    ts = day.replace(hour=int(rng.uniform(0, 23)), minute=int(rng.uniform(0, 59)))
    rows = []
    for i in range(int(rng.randint(2, 6))):
        row = gen._base_row(user, ts + timedelta(minutes=i * 2), gen.EventType.FILE_ACCESS)
        row["bytes_transferred"] = user.typical_file_access_mb * rng.uniform(3, 8)
        row["resource_count"] = int(rng.randint(5, 25))
        row["is_anomalous"] = True
        row["anomaly_type"] = gen.AnomalyType.DATA_EXFILTRATION.value
        rows.append(row)
    return rows


def subtle_resource_abuse(user, day, rng):
    ts = day.replace(hour=int(rng.uniform(0, 23)), minute=int(rng.uniform(0, 59)))
    rows = []
    for i in range(int(rng.randint(1, 4))):
        row = gen._base_row(user, ts + timedelta(minutes=i * 3), gen.EventType.VM_CREATE)
        row["instance_count"] = int(rng.randint(3, 10))
        row["source_region"] = rng.choice(gen.REGIONS)
        row["is_anomalous"] = True
        row["anomaly_type"] = gen.AnomalyType.RESOURCE_ABUSE.value
        rows.append(row)
    return rows


def generate_variant(name: str, seed: int) -> pd.DataFrame:
    orig_normal = gen.generate_normal_day
    orig_injectors = dict(gen.ANOMALY_INJECTORS)
    try:
        if name in ("noisy_normal", "hard"):
            gen.generate_normal_day = make_noisy_normal(orig_normal)
        if name in ("subtle_attacks", "hard"):
            gen.ANOMALY_INJECTORS[gen.AnomalyType.CREDENTIAL_COMPROMISE] = subtle_credential
            gen.ANOMALY_INJECTORS[gen.AnomalyType.DATA_EXFILTRATION] = subtle_exfiltration
            gen.ANOMALY_INJECTORS[gen.AnomalyType.RESOURCE_ABUSE] = subtle_resource_abuse
        return gen.generate_logs(random_state=seed)
    finally:
        gen.generate_normal_day = orig_normal
        gen.ANOMALY_INJECTORS.clear()
        gen.ANOMALY_INJECTORS.update(orig_injectors)


# ----------------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------------

def zscore_strict_scores(X_train, X_test, seed):
    """Like zscore, but a feature with zero variance in normal training data
    (never changes, e.g. the failed-login indicator) makes any deviation
    maximally anomalous instead of scoring only its raw scaled value."""
    const = X_train.std(axis=0) == 0
    def score(X):
        base = np.abs(X[:, ~const]).max(axis=1)
        flag = (np.abs(X[:, const]) > 1e-6).any(axis=1) if const.any() else np.zeros(len(X), bool)
        return np.where(flag, 1e3, base)
    return score(X_train), score(X_test)


def autoencoder_scores(X_train, X_test, seed):
    keras.utils.set_random_seed(seed)            # seed AFTER nothing resets it below
    d = X_train.shape[1]
    inputs = keras.Input(shape=(d,))
    x = keras.layers.Dense(16, activation="relu")(inputs)
    x = keras.layers.Dense(8, activation="relu", name="bottleneck")(x)
    x = keras.layers.Dense(16, activation="relu")(x)
    model = keras.Model(inputs, keras.layers.Dense(d, activation="linear")(x))
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, X_train, epochs=30, batch_size=256, validation_split=0.1,
              callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)], verbose=0)
    err = lambda X: np.mean(np.square(X - model.predict(X, verbose=0)), axis=1)
    return err(X_train), err(X_test)


FUNCS = {"autoencoder": autoencoder_scores, "zscore": zscore_scores, "zscore_strict": zscore_strict_scores,
         "pca": pca_scores, "iforest": iforest_scores, "ocsvm": ocsvm_scores}


def prepare(df: pd.DataFrame):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    split = df["timestamp"].min() + pd.Timedelta(days=TRAIN_DAYS)
    train_normal = df[(df["timestamp"] < split) & (~df["is_anomalous"])].reset_index(drop=True)
    test_df = df[df["timestamp"] >= split].reset_index(drop=True)
    baselines = build_user_baselines(train_normal)
    Xtr_df, enc = build_features(train_normal, baselines, fit_encoder=True)
    Xte_df, _ = build_features(test_df, baselines, encoder=enc, fit_encoder=False)
    mean, std = Xtr_df.mean(), Xtr_df.std().replace(0, 1)
    return (((Xtr_df - mean) / std).values.astype(np.float32),
            ((Xte_df - mean) / std).values.astype(np.float32), test_df)


def run(variants, seeds, baseline_seeds):
    records = []
    for variant in variants:
        t0 = time.time()
        df = generate_variant(variant, RANDOM_SEED)
        X_train, X_test, test_df = prepare(df)
        y = test_df["is_anomalous"].values
        print(f"\n=== {variant}: {len(df):,} events | train {len(X_train):,} | test {len(X_test):,} "
              f"({y.mean():.3%} anomalous) | generated+prepared in {time.time() - t0:.0f}s ===")
        n_seeds = baseline_seeds if variant == "baseline" else seeds
        for method in METHODS:
            for seed in range(1 if method in DETERMINISTIC else n_seeds):
                t1 = time.time()
                tr, te = FUNCS[method](X_train, X_test, seed)
                thr = np.percentile(tr, RECONSTRUCTION_ERROR_PERCENTILE)
                res = evaluate_by_anomaly_type(test_df, te > thr).set_index("anomaly_type")
                rec = {"variant": variant, "method": method, "seed": seed,
                       "average_precision": average_precision_score(y, te), "roc_auc": roc_auc_score(y, te),
                       "binary_precision": res.loc["ALL (binary)", "precision"],
                       "binary_recall": res.loc["ALL (binary)", "recall"],
                       "binary_f1": res.loc["ALL (binary)", "f1"]}
                for t in res.index:
                    if t != "ALL (binary)":
                        rec[f"recall_{t}"] = res.loc[t, "recall"]
                records.append(rec)
                print(f"  {method:<14} seed {seed}: AP {rec['average_precision']:.3f}  F1 {rec['binary_f1']:.3f}  ({time.time() - t1:.0f}s)")

    runs = pd.DataFrame(records)
    runs.to_csv(REPORTS_DIR / "extra_experiments_runs.csv", index=False)
    cols = [c for c in runs.columns if c not in ("variant", "method", "seed")]
    summary = runs.groupby(["variant", "method"])[cols].agg(["mean", "std"]).round(3)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index().fillna(0.0)
    summary.to_csv(REPORTS_DIR / "extra_experiments_summary.csv", index=False)

    for metric, label in (("average_precision", "Average precision (mean +/- std over seeds)"), ("binary_f1", "Binary F1 at the P99 threshold rule")):
        print(f"\n{'=' * 90}\n{label}\n{'=' * 90}")
        table = pd.DataFrame(index=[m for m in METHODS], columns=variants, dtype=object)
        for _, r in summary.iterrows():
            table.loc[r["method"], r["variant"]] = f"{r[metric + '_mean']:.3f} +/- {r[metric + '_std']:.3f}"
        print(table.to_string())
    print(f"\nSaved {REPORTS_DIR / 'extra_experiments_summary.csv'} and extra_experiments_runs.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", type=int, default=3, help="seeds for the harder variants")
    ap.add_argument("--baseline-seeds", type=int, default=5, help="seeds for the unchanged simulator")
    ap.add_argument("--quick", action="store_true", help="1 seed, baseline and hard variants only")
    a = ap.parse_args()
    if a.quick:
        run(["baseline", "hard"], 1, 1)
    else:
        run([v for v in a.variants.split(",") if v], a.seeds, a.baseline_seeds)
