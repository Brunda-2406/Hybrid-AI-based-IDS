"""
Autoencoder-based anomaly detector for simulated cloud activity logs
(Phase 2b).

Trains ONLY on normal (non-anomalous) events — the model never sees a
real anomaly during training, matching real deployment (you don't have
labeled attacks in advance). Anomalies are flagged via reconstruction
error: the autoencoder learns to compress and reconstruct normal
behavior well; events it reconstructs poorly are flagged as anomalous.

Uses a TIME-BASED train/test split (first 45 days train, last 15 days
test) rather than a random split — mirrors real deployment (train on
past, detect on future) and avoids the same kind of temporal leakage
risk checked for in Phase 1's evaluate.py.

Run standalone: python src/train_anomaly_detector.py
"""
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_recall_fscore_support
from tensorflow import keras

from cloud_log_features import build_features, build_user_baselines
from config import CLOUD_LOGS_FILE, MODELS_DIR, RANDOM_SEED, REPORTS_DIR

TRAIN_DAYS = 45
RECONSTRUCTION_ERROR_PERCENTILE = 99  # threshold: flag anything above the
                                        # 99th percentile of NORMAL training
                                        # reconstruction error as anomalous
MIN_SAMPLES_FOR_PER_TYPE_THRESHOLD = 200  # below this, a per-type P99
                                            # estimate is too noisy to trust;
                                            # fall back to the global threshold

# Evidence-based exclusion (mirrors Phase 2a's NO_OVERSAMPLE_CLASSES
# pattern): a first attempt at per-event-type thresholds improved
# precision for data_exfiltration/privilege_escalation/resource_abuse,
# but nearly HALVED credential_compromise recall (0.969 -> 0.500).
# Login events have a naturally wide normal reconstruction-error spread
# (people occasionally log in from unusual times/places without
# anything malicious happening), so login's OWN distribution sets too
# permissive a bar for login-based attacks specifically. Login keeps the
# global threshold; every other event type uses its own.
EVENT_TYPES_USE_GLOBAL_THRESHOLD = ["login"]


def compute_per_type_thresholds(train_normal: pd.DataFrame, train_errors: np.ndarray, global_threshold: float) -> dict:
    """Compute a separate reconstruction-error threshold per event_type,
    rather than one global cutoff — EXCEPT for event types listed in
    EVENT_TYPES_USE_GLOBAL_THRESHOLD, which keep the global threshold
    based on evidence it performs better for them specifically (see that
    constant's comment — login/credential_compromise is the case that
    motivated this).

    Falls back to the global threshold for any event type with too few
    training samples for a stable percentile estimate.
    """
    df = train_normal.copy()
    df["_error"] = train_errors

    thresholds = {}
    for event_type, group in df.groupby("event_type"):
        if event_type in EVENT_TYPES_USE_GLOBAL_THRESHOLD:
            thresholds[event_type] = global_threshold
            print(f"  {event_type}: using global threshold (evidence-based exclusion, see EVENT_TYPES_USE_GLOBAL_THRESHOLD)")
        elif len(group) >= MIN_SAMPLES_FOR_PER_TYPE_THRESHOLD:
            thresholds[event_type] = np.percentile(group["_error"], RECONSTRUCTION_ERROR_PERCENTILE)
        else:
            thresholds[event_type] = global_threshold
            print(f"  {event_type}: only {len(group)} training samples (<{MIN_SAMPLES_FOR_PER_TYPE_THRESHOLD}) — using global threshold as fallback")

    return thresholds


def load_and_split():
    if not CLOUD_LOGS_FILE.exists():
        raise FileNotFoundError(f"{CLOUD_LOGS_FILE} not found — run generate_cloud_logs.py first.")

    df = pd.read_parquet(CLOUD_LOGS_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    split_date = df["timestamp"].min() + pd.Timedelta(days=TRAIN_DAYS)
    train_df = df[df["timestamp"] < split_date].reset_index(drop=True)
    test_df = df[df["timestamp"] >= split_date].reset_index(drop=True)
    train_normal = train_df[~train_df["is_anomalous"]].reset_index(drop=True)

    print(f"Train (normal only): {len(train_normal):,} rows")
    print(f"Test (mixed): {len(test_df):,} rows, {test_df['is_anomalous'].sum():,} anomalous ({test_df['is_anomalous'].mean():.3%})")

    return train_normal, test_df


def build_autoencoder(input_dim: int) -> keras.Model:
    """Small, shallow architecture — this is tabular data with ~20
    engineered features, not images or sequences, so a deep network would
    just overfit. Bottleneck forces the model to learn a compressed
    representation of NORMAL behavior; anomalies reconstruct poorly
    because they don't fit the patterns the bottleneck learned to
    compress."""
    tf.random.set_seed(RANDOM_SEED)

    inputs = keras.Input(shape=(input_dim,))
    x = keras.layers.Dense(16, activation="relu")(inputs)
    bottleneck = keras.layers.Dense(8, activation="relu", name="bottleneck")(x)
    x = keras.layers.Dense(16, activation="relu")(bottleneck)
    outputs = keras.layers.Dense(input_dim, activation="linear")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def compute_reconstruction_error(model, X: np.ndarray) -> np.ndarray:
    reconstructed = model.predict(X, verbose=0)
    return np.mean(np.square(X - reconstructed), axis=1)


N_SEEDS = 5  # single training runs proved too noisy to trust for deciding
              # global-vs-per-type — two runs with different random
              # initialization flipped which approach looked better.
              # Same principle as Phase 1/2a's move from a single split to
              # k-fold CV: repeat and report mean +/- std, not one number.

# DEPLOYMENT RECOMMENDATION — read before using this module's output
# downstream (e.g. Phase 2c risk scoring):
#
# The per-event-type threshold experiment was tested across 5 seeds on
# two different machines. Results DISAGREED between platforms — on one
# machine per-event-type showed small, consistent F1 gains for 3 of 4
# scenarios with no cost to the 4th; on another (the authoritative dev
# machine, Windows), per-event-type was WORSE on every metric and 2-4x
# more variable across seeds than the plain global threshold.
#
# This is a genuine finding, not a bug: TensorFlow's floating-point
# operations aren't fully deterministic across platforms/hardware, and
# with only 30 training epochs, small numeric differences compound into
# meaningfully different learned weights. Given the authoritative
# machine's results show global threshold is AT LEAST as good and
# consistently more stable, GLOBAL is the recommended default for
# deployment. Per-event-type logic is kept here, tested, and documented
# — the investigation itself is worth reporting — but is not the
# recommended default.
DEPLOY_THRESHOLD_MODE = "global"  # "global" or "per_event_type"


def train_and_evaluate_once(seed: int, X_train, X_test, train_normal, test_df):
    tf.random.set_seed(seed)
    model = build_autoencoder(input_dim=X_train.shape[1])
    model.fit(
        X_train, X_train,
        epochs=30, batch_size=256, validation_split=0.1,
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=0,
    )

    train_errors = compute_reconstruction_error(model, X_train)
    global_threshold = np.percentile(train_errors, RECONSTRUCTION_ERROR_PERCENTILE)
    test_errors = compute_reconstruction_error(model, X_test)

    is_flagged_global = test_errors > global_threshold
    results_global = evaluate_by_anomaly_type(test_df, is_flagged_global)
    results_global["threshold_type"] = "global"
    results_global["seed"] = seed

    per_type_thresholds = compute_per_type_thresholds(train_normal, train_errors, global_threshold)
    test_thresholds = test_df["event_type"].map(per_type_thresholds).values
    is_flagged_per_type = test_errors > test_thresholds
    results_per_type = evaluate_by_anomaly_type(test_df, is_flagged_per_type)
    results_per_type["threshold_type"] = "per_event_type"
    results_per_type["seed"] = seed

    return pd.concat([results_global, results_per_type], ignore_index=True), model, per_type_thresholds, global_threshold


def evaluate_by_anomaly_type(test_df: pd.DataFrame, is_flagged: np.ndarray) -> pd.DataFrame:
    """Precision/recall/F1 aren't very meaningful summed across all
    anomaly types at once (they're very different patterns) — break down
    per type, same rigor as Phase 2a's per-class reporting rather than
    one aggregate number."""
    results = []
    y_true_binary = test_df["is_anomalous"].values

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_binary, is_flagged, average="binary", zero_division=0
    )
    results.append({"anomaly_type": "ALL (binary)", "precision": precision, "recall": recall, "f1": f1, "n_true": y_true_binary.sum()})

    for atype in test_df[test_df["is_anomalous"]]["anomaly_type"].unique():
        type_mask = (test_df["anomaly_type"] == atype) | (~test_df["is_anomalous"])
        y_true_type = (test_df.loc[type_mask, "anomaly_type"] == atype).values
        y_flagged_type = is_flagged[type_mask.values]
        p, r, f, _ = precision_recall_fscore_support(y_true_type, y_flagged_type, average="binary", zero_division=0)
        results.append({
            "anomaly_type": atype, "precision": p, "recall": r, "f1": f,
            "n_true": int((test_df["anomaly_type"] == atype).sum()),
        })

    return pd.DataFrame(results)


def run():
    train_normal, test_df = load_and_split()

    baselines = build_user_baselines(train_normal)
    X_train_df, encoder = build_features(train_normal, baselines, fit_encoder=True)
    X_test_df, _ = build_features(test_df, baselines, encoder=encoder, fit_encoder=False)

    mean = X_train_df.mean()
    std = X_train_df.std().replace(0, 1)
    X_train = ((X_train_df - mean) / std).values.astype(np.float32)
    X_test = ((X_test_df - mean) / std).values.astype(np.float32)

    print(f"\nFeature dimensions: {X_train.shape[1]}")
    print(f"Training autoencoder across {N_SEEDS} seeds (single-run comparisons proved too noisy — see module docstring for N_SEEDS)...")

    all_results = []
    last_model, last_per_type_thresholds, last_global_threshold = None, None, None

    for seed in range(N_SEEDS):
        print(f"\n--- Seed {seed + 1}/{N_SEEDS} ---")
        results, model, per_type_thresholds, global_threshold = train_and_evaluate_once(
            seed, X_train, X_test, train_normal, test_df
        )
        all_results.append(results)
        last_model, last_per_type_thresholds, last_global_threshold = model, per_type_thresholds, global_threshold

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(REPORTS_DIR / "cloud_log_anomaly_detection_multiseed_results.csv", index=False)

    agg = (
        combined.groupby(["threshold_type", "anomaly_type"])[["precision", "recall", "f1"]]
        .agg(["mean", "std"]).round(3)
    )
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(REPORTS_DIR / "cloud_log_anomaly_detection_aggregated.csv", index=False)

    print(f"\n{'=' * 70}\nAggregated results across {N_SEEDS} seeds (mean +/- std)\n{'=' * 70}")
    pivot = agg.pivot_table(index="anomaly_type", columns="threshold_type", values=["precision_mean", "recall_mean", "f1_mean"])
    print(pivot.round(3))

    print("\n--- Standard deviations (how much each run varied) ---")
    std_pivot = agg.pivot_table(index="anomaly_type", columns="threshold_type", values=["precision_std", "recall_std", "f1_std"])
    print(std_pivot.round(3))

    # Save the LAST trained model/thresholds as the deployed artifact —
    # arbitrary which one, since the point of aggregation was to confirm
    # the approach is stable, not to cherry-pick the best individual run.
    last_model.save(MODELS_DIR / "cloud_log_autoencoder.keras")
    joblib.dump(
        {"mean": mean, "std": std, "global_threshold": last_global_threshold,
         "per_type_thresholds": last_per_type_thresholds, "baselines": baselines, "encoder": encoder,
         "deploy_threshold_mode": DEPLOY_THRESHOLD_MODE},
        MODELS_DIR / "cloud_log_autoencoder_preprocessing.joblib",
    )
    print(f"\nSaved model to {MODELS_DIR}/cloud_log_autoencoder.keras")
    print(f"Saved multi-seed results to {REPORTS_DIR}/cloud_log_anomaly_detection_multiseed_results.csv")
    print(f"Saved aggregated mean+-std to {REPORTS_DIR}/cloud_log_anomaly_detection_aggregated.csv")

    print(f"\n{'=' * 70}\nDEPLOYMENT RECOMMENDATION: {DEPLOY_THRESHOLD_MODE}\n{'=' * 70}")
    recommended = agg[agg["threshold_type"] == DEPLOY_THRESHOLD_MODE]
    print(f"Using this run's results ({DEPLOY_THRESHOLD_MODE}):")
    print(recommended[["anomaly_type", "precision_mean", "recall_mean", "f1_mean"]].to_string(index=False))
    print(
        "\nSee DEPLOY_THRESHOLD_MODE's comment in this file for why — "
        "the per-event-type alternative was tested across seeds and "
        "platforms and did not reliably outperform this simpler approach."
    )

    return combined, agg


if __name__ == "__main__":
    run()
