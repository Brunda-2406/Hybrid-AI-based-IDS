"""
Phase 3 extension — simple baselines for the cloud-log anomaly detector.

Question answered: does the autoencoder do anything a much simpler method
cannot? Four baselines are scored on EXACTLY the same split, the same
standardised feature matrix and the same metric code as the Phase 2b
autoencoder:

  zscore  - largest absolute z-score across the features (per-feature
            standardisation, no learning)
  pca     - reconstruction error after projecting onto 8 principal
            components (a linear "autoencoder" with the same bottleneck
            width as the neural one)
  iforest - Isolation Forest (200 trees)
  ocsvm   - one-class SVM, RBF kernel, nu = 0.01, fitted on a random
            20,000-row sample of the normal training data (it scales
            poorly with rows)

Every method is trained on NORMAL training events only and uses the same
rule as the autoencoder: flag a test event when its score exceeds the 99th
percentile of that method's scores on the training data. Methods with
randomness (iforest, ocsvm) run for 5 seeds; zscore and pca are
deterministic and run once.

Reuses load_and_split() and evaluate_by_anomaly_type() from
train_anomaly_detector.py, so the split and metrics cannot drift from the
autoencoder's. Nothing in the existing project is modified.

Run from src/ (after generate_cloud_logs.py and train_anomaly_detector.py):

    python train_baselines.py

Writes reports/cloud_log_baseline_comparison.csv. If the Phase 2b results
file and saved model exist, the autoencoder's own numbers are included for
side-by-side comparison, plus threshold-free scores (average precision and
ROC-AUC) for every method.
"""
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import OneClassSVM

from cloud_log_features import build_features, build_user_baselines
from config import MODELS_DIR, REPORTS_DIR
from train_anomaly_detector import RECONSTRUCTION_ERROR_PERCENTILE, evaluate_by_anomaly_type, load_and_split

N_SEEDS = 5
OCSVM_FIT_ROWS = 20_000
PCA_COMPONENTS = 8


def zscore_scores(X_train, X_test, seed):
    # Features are already standardised with training-normal statistics.
    return np.abs(X_train).max(axis=1), np.abs(X_test).max(axis=1)


def pca_scores(X_train, X_test, seed):
    pca = PCA(n_components=PCA_COMPONENTS, random_state=0).fit(X_train)

    def err(X):
        return np.mean(np.square(X - pca.inverse_transform(pca.transform(X))), axis=1)

    return err(X_train), err(X_test)


def iforest_scores(X_train, X_test, seed):
    model = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X_train)
    return -model.score_samples(X_train), -model.score_samples(X_test)


def ocsvm_scores(X_train, X_test, seed):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X_train), size=min(OCSVM_FIT_ROWS, len(X_train)), replace=False)
    sample = X_train[idx]
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01).fit(sample)
    return -model.decision_function(sample), -model.decision_function(X_test)


METHODS = {
    "zscore": (zscore_scores, 1),
    "pca": (pca_scores, 1),
    "iforest": (iforest_scores, N_SEEDS),
    "ocsvm": (ocsvm_scores, N_SEEDS),
}


def autoencoder_rows(X_test, test_df):
    """Autoencoder numbers for comparison: the 5-seed means already saved
    by train_anomaly_detector.py, plus threshold-free scores computed with
    the saved (last-seed) model."""
    rows, auc = [], None
    agg_path = REPORTS_DIR / "cloud_log_anomaly_detection_aggregated.csv"
    if agg_path.exists():
        agg = pd.read_csv(agg_path)
        agg = agg[agg["threshold_type"] == "global"]
        for _, r in agg.iterrows():
            rows.append({"method": "autoencoder", "anomaly_type": r["anomaly_type"],
                         "precision_mean": r["precision_mean"], "precision_std": r["precision_std"],
                         "recall_mean": r["recall_mean"], "recall_std": r["recall_std"],
                         "f1_mean": r["f1_mean"], "f1_std": r["f1_std"]})
    model_path = MODELS_DIR / "cloud_log_autoencoder.keras"
    if model_path.exists():
        from tensorflow import keras
        model = keras.models.load_model(model_path)
        err = np.mean(np.square(X_test - model.predict(X_test, verbose=0)), axis=1)
        y = test_df["is_anomalous"].values
        auc = (average_precision_score(y, err), roc_auc_score(y, err))
    return rows, auc


def run():
    train_normal, test_df = load_and_split()
    baselines = build_user_baselines(train_normal)
    X_train_df, encoder = build_features(train_normal, baselines, fit_encoder=True)
    X_test_df, _ = build_features(test_df, baselines, encoder=encoder, fit_encoder=False)
    mean = X_train_df.mean()
    std = X_train_df.std().replace(0, 1)
    X_train = ((X_train_df - mean) / std).values.astype(np.float32)
    X_test = ((X_test_df - mean) / std).values.astype(np.float32)
    y_true = test_df["is_anomalous"].values
    print(f"Features: {X_train.shape[1]} | train (normal) {len(X_train):,} | test {len(X_test):,} ({y_true.mean():.3%} anomalous)\n")

    runs, threshold_free = [], []
    for name, (fn, n_runs) in METHODS.items():
        for seed in range(n_runs):
            t0 = time.time()
            tr, te = fn(X_train, X_test, seed)
            threshold = np.percentile(tr, RECONSTRUCTION_ERROR_PERCENTILE)
            res = evaluate_by_anomaly_type(test_df, te > threshold)
            res["method"], res["seed"] = name, seed
            runs.append(res)
            threshold_free.append({"method": name, "seed": seed,
                                   "average_precision": average_precision_score(y_true, te),
                                   "roc_auc": roc_auc_score(y_true, te)})
            print(f"{name:<8} seed {seed}: {time.time() - t0:5.1f}s")

    combined = pd.concat(runs, ignore_index=True)
    agg = (combined.groupby(["method", "anomaly_type"])[["precision", "recall", "f1"]].agg(["mean", "std"]).round(3))
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index().fillna(0.0)   # std of a single deterministic run is 0

    ae_rows, ae_auc = autoencoder_rows(X_test, test_df)
    if ae_rows:
        agg = pd.concat([agg, pd.DataFrame(ae_rows)], ignore_index=True)

    out = REPORTS_DIR / "cloud_log_baseline_comparison.csv"
    agg.to_csv(out, index=False)

    tf_df = pd.DataFrame(threshold_free).groupby("method")[["average_precision", "roc_auc"]].mean().round(3)
    if ae_auc is not None:
        tf_df.loc["autoencoder (saved model, 1 run)"] = [round(ae_auc[0], 3), round(ae_auc[1], 3)]
    tf_df.to_csv(REPORTS_DIR / "cloud_log_baseline_threshold_free.csv")

    order = ["autoencoder", "zscore", "pca", "iforest", "ocsvm"]
    for metric in ("recall_mean", "precision_mean", "f1_mean"):
        pivot = agg.pivot_table(index="method", columns="anomaly_type", values=metric).reindex([m for m in order if m in agg["method"].values])
        print(f"\n{'=' * 78}\n{metric} (same split, same threshold rule: P{RECONSTRUCTION_ERROR_PERCENTILE} of training scores)\n{'=' * 78}")
        print(pivot.round(3).to_string())
    print(f"\n{'=' * 78}\nThreshold-free (no threshold choice involved; higher is better)\n{'=' * 78}")
    print(tf_df.to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    run()
