"""
Phase 2d dashboard — data loading and scoring logic.

Deliberately kept separate from the Streamlit UI (dashboard_app.py) so
this layer can be tested with plain Python, without needing a browser or
a running Streamlit server. dashboard_app.py imports everything it needs
from here.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from cloud_log_features import build_features
from config import (
    CATEGORY_LABELS, CLOUD_LOGS_FILE, MODELS_DIR, PROCESSED_MULTICLASS_FILE,
    RANDOM_SEED, REPORTS_DIR, TARGET_COLUMN,
)
from risk_scoring import fuse_risk, score_log_event, score_network_event

LIVE_FEED_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "live_feed.jsonl"

EVENT_TYPE_TO_LIKELY_ANOMALY_TYPE = {
    "login": "credential_compromise",
    "admin_action": "privilege_escalation",
    "file_access": "data_exfiltration",
    "vm_create": "resource_abuse",
}

TRAIN_DAYS = 45  # must match train_anomaly_detector.py's split


# --------------------------- Model loading ----------------------------------

def load_network_model():
    model = joblib.load(MODELS_DIR / "final_xgboost_multiclass.joblib")
    feature_columns = joblib.load(MODELS_DIR / "final_model_feature_columns.joblib")
    return model, feature_columns


def load_autoencoder():
    model = keras.models.load_model(MODELS_DIR / "cloud_log_autoencoder.keras")
    prep = joblib.load(MODELS_DIR / "cloud_log_autoencoder_preprocessing.joblib")
    return model, prep


def models_available() -> dict:
    """Check which artifacts exist, so the dashboard can degrade
    gracefully (show a clear message) instead of crashing if a phase
    hasn't been run yet."""
    return {
        "network_model": (MODELS_DIR / "final_xgboost_multiclass.joblib").exists(),
        "autoencoder": (MODELS_DIR / "cloud_log_autoencoder.keras").exists(),
        "multiclass_data": PROCESSED_MULTICLASS_FILE.exists(),
        "cloud_log_data": CLOUD_LOGS_FILE.exists(),
    }


# --------------------------- Network flow scoring ----------------------------

def score_network_row(feature_row: pd.DataFrame, model, feature_columns: list) -> dict:
    X = feature_row[feature_columns]
    predicted_idx = model.predict(X)[0]
    confidence = model.predict_proba(X)[0][predicted_idx]
    predicted_class = CATEGORY_LABELS[predicted_idx]
    return score_network_event(predicted_class, confidence)


def load_network_replay_sample(n_events: int = 100, random_state: int = RANDOM_SEED) -> pd.DataFrame:
    """Sample flows for the 'live feed' replay. CIC-IDS2017's Timestamp
    column was dropped early (Phase 1) as a potentially leaky feature, so
    there's no real chronological order here — flows are shuffled and
    replayed in that shuffled order to simulate a stream, not literal
    historical order. The cloud log replay (below) has genuine
    timestamps and is the more realistic "live" demo."""
    df = pd.read_parquet(PROCESSED_MULTICLASS_FILE)
    sample = df.sample(n=min(n_events, len(df)), random_state=random_state).reset_index(drop=True)
    return sample


def score_network_replay(sample: pd.DataFrame, model, feature_columns: list) -> pd.DataFrame:
    records = []
    for i in range(len(sample)):
        row = sample.iloc[[i]].drop(columns=[TARGET_COLUMN])
        result = score_network_row(row, model, feature_columns)
        true_class = CATEGORY_LABELS[int(sample.iloc[i][TARGET_COLUMN])]
        records.append({
            "step": i, "true_class": true_class, "predicted_class": result["detected_type"],
            "confidence": result["confidence"], "risk_score": result["risk_score"],
            "severity": result["severity"], "borderline": result["borderline"],
        })
    return pd.DataFrame(records)


# --------------------------- Cloud log scoring -------------------------------

def load_cloud_log_replay_data(n_events: int = 100) -> pd.DataFrame:
    """Real test-period events, in real chronological order — this is
    the genuine 'live replay' demo, since these events have real
    timestamps and a real time-based train/test split behind them."""
    df = pd.read_parquet(CLOUD_LOGS_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    split_date = df["timestamp"].min() + pd.Timedelta(days=TRAIN_DAYS)
    test_df = df[df["timestamp"] >= split_date].sort_values("timestamp").reset_index(drop=True)
    return test_df.head(n_events)


def score_cloud_log_replay(sample: pd.DataFrame, model, prep: dict) -> pd.DataFrame:
    mean, std = prep["mean"], prep["std"]
    global_threshold = prep["global_threshold"]
    per_type_thresholds = prep.get("per_type_thresholds", {})
    deploy_mode = prep.get("deploy_threshold_mode", "global")

    features, _ = build_features(sample, prep["baselines"], encoder=prep["encoder"], fit_encoder=False)
    X = ((features - mean) / std).values.astype(np.float32)
    reconstructed = model.predict(X, verbose=0)
    errors = np.mean(np.square(X - reconstructed), axis=1)

    records = []
    for i in range(len(sample)):
        row = sample.iloc[i]
        error = errors[i]
        threshold = global_threshold if deploy_mode == "global" else per_type_thresholds.get(row["event_type"], global_threshold)
        is_flagged = error > threshold
        inferred_type = EVENT_TYPE_TO_LIKELY_ANOMALY_TYPE.get(row["event_type"])
        true_type = row["anomaly_type"] if row["is_anomalous"] else "normal"

        if is_flagged and inferred_type:
            result = score_log_event(inferred_type, error, threshold)
            risk_score, severity, borderline = result["risk_score"], result["severity"], result["borderline"]
        else:
            risk_score, severity, borderline = 0.0, "Low", False

        records.append({
            "step": i, "timestamp": row["timestamp"], "user_id": row["user_id"],
            "event_type": row["event_type"], "true_type": true_type, "inferred_type": inferred_type,
            "flagged": bool(is_flagged), "reconstruction_error": round(float(error), 4),
            "threshold": round(float(threshold), 4), "risk_score": risk_score,
            "severity": severity, "borderline": borderline,
        })
    return pd.DataFrame(records)


# --------------------------- Evaluation results (for Model Performance tab) --

def load_phase2a_results():
    path = REPORTS_DIR / "fold_results_smote_refined.csv"
    return pd.read_csv(path) if path.exists() else None


def load_phase2b_results():
    path = REPORTS_DIR / "cloud_log_anomaly_detection_aggregated.csv"
    return pd.read_csv(path) if path.exists() else None


def load_sensitivity_results():
    path = REPORTS_DIR / "risk_sensitivity_analysis.csv"
    return pd.read_csv(path) if path.exists() else None


def load_confidence_floor_comparison():
    path = REPORTS_DIR / "confidence_floor_before_after.csv"
    return pd.read_csv(path) if path.exists() else None


# --------------------------- Live feed (from attack_injector.py) -------------

def read_live_feed_events(last_count: int = 0) -> tuple:
    """Read events from live_feed.jsonl beyond the last_count already
    processed. Returns (new_events, new_total_count). Tolerant of the
    file not existing yet (no events sent) or a line being mid-write
    (skips malformed lines rather than crashing the dashboard)."""
    if not LIVE_FEED_FILE.exists():
        return [], last_count

    with open(LIVE_FEED_FILE) as f:
        lines = f.readlines()

    new_lines = lines[last_count:]
    events = []
    for line in new_lines:
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # likely a line still being written; pick it up next poll

    return events, len(lines)


def score_live_network_event(event: dict, model, feature_columns: list) -> dict:
    """Score one event received from attack_injector.py (event_category
    == 'network'). Reconstructs a single-row DataFrame matching the
    model's expected feature order."""
    features = event["features"]
    row = pd.DataFrame([{col: features.get(col, 0.0) for col in feature_columns}])
    result = score_network_row(row, model, feature_columns)
    result["true_label"] = event.get("true_label")
    result["received_at"] = event.get("_received_at")
    result["source_addr"] = event.get("_source_addr")
    return result


def score_live_log_event(event: dict, model, prep) -> dict:
    """Score one event received from attack_injector.py (event_category
    == 'cloud_log')."""
    raw = event["event"]
    row = pd.DataFrame([raw])
    row["timestamp"] = pd.to_datetime(row["timestamp"])

    mean, std = prep["mean"], prep["std"]
    global_threshold = prep["global_threshold"]
    per_type_thresholds = prep.get("per_type_thresholds", {})
    deploy_mode = prep.get("deploy_threshold_mode", "global")

    features, _ = build_features(row, prep["baselines"], encoder=prep["encoder"], fit_encoder=False)
    X = ((features - mean) / std).values.astype(np.float32)
    reconstructed = model.predict(X, verbose=0)
    error = float(np.mean(np.square(X - reconstructed), axis=1)[0])

    event_type = raw["event_type"]
    threshold = global_threshold if deploy_mode == "global" else per_type_thresholds.get(event_type, global_threshold)
    is_flagged = error > threshold
    inferred_type = EVENT_TYPE_TO_LIKELY_ANOMALY_TYPE.get(event_type)

    if is_flagged and inferred_type:
        result = score_log_event(inferred_type, error, threshold)
    else:
        result = {"detected_type": None, "confidence": 0.0, "risk_score": 0.0, "severity": "Low", "borderline": False}

    result["event_type"] = event_type
    result["flagged"] = bool(is_flagged)
    result["reconstruction_error"] = round(error, 4)
    result["threshold"] = round(float(threshold), 4)
    result["true_label"] = event.get("true_label")
    result["received_at"] = event.get("_received_at")
    result["source_addr"] = event.get("_source_addr")
    return result


# --------------------------- Fusion demo -------------------------------------

def run_fusion_demo(network_class: str, network_confidence: float,
                     log_anomaly_type: str, log_error: float, log_threshold: float) -> dict:
    net_result = score_network_event(network_class, network_confidence)
    log_result = score_log_event(log_anomaly_type, log_error, log_threshold)
    fused = fuse_risk(net_result, log_result)
    return {"network": net_result, "log": log_result, "fused": fused}
