"""
Phase 2c end-to-end demonstration: final trained model -> prediction ->
risk score, for BOTH detection paths (network flows AND cloud logs).

Run standalone: python src/demo_risk_pipeline.py
"""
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

# Real deployment constraint: the autoencoder outputs a reconstruction
# error, not a labeled anomaly type — but score_log_event() needs a type
# to apply the right severity weight. This maps each event_type to the
# anomaly type it's associated with, BY CONSTRUCTION in generate_cloud_logs.py
# (e.g. credential-compromise anomalies are always injected as login
# events). This is an inference from something genuinely observable in
# real logs (event_type), not a lookup of the ground-truth label — the
# demo also prints the true label separately, for validation only.
EVENT_TYPE_TO_LIKELY_ANOMALY_TYPE = {
    "login": "credential_compromise",
    "admin_action": "privilege_escalation",
    "file_access": "data_exfiltration",
    "vm_create": "resource_abuse",
}


# --------------------------- Network flow path -----------------------------

def score_new_flow(feature_row: pd.DataFrame, model, feature_columns: list) -> dict:
    X = feature_row[feature_columns]
    predicted_idx = model.predict(X)[0]
    confidence = model.predict_proba(X)[0][predicted_idx]
    predicted_class = CATEGORY_LABELS[predicted_idx]
    return score_network_event(predicted_class, confidence)


def sample_real_flows_per_class(n_per_class: int = 1, random_state: int = RANDOM_SEED) -> pd.DataFrame:
    """NOTE: the final model trained on the FULL dataset, so these rows
    were seen during training — this demonstrates pipeline MECHANICS,
    not generalization performance (use train_multiclass.py's k-fold
    results for reported metrics)."""
    if not PROCESSED_MULTICLASS_FILE.exists():
        raise FileNotFoundError(f"{PROCESSED_MULTICLASS_FILE} not found — run preprocess_multiclass.py first.")

    df = pd.read_parquet(PROCESSED_MULTICLASS_FILE)
    samples = []
    for cls in sorted(df[TARGET_COLUMN].unique()):
        class_rows = df[df[TARGET_COLUMN] == cls]
        n = min(n_per_class, len(class_rows))
        samples.append(class_rows.sample(n=n, random_state=random_state))
    return pd.concat(samples, ignore_index=True)


def demo_network_path():
    print("=" * 70)
    print("NETWORK FLOW PATH (Phase 2a model -> risk score)")
    print("=" * 70)

    model = joblib.load(MODELS_DIR / "final_xgboost_multiclass.joblib")
    feature_columns = joblib.load(MODELS_DIR / "final_model_feature_columns.joblib")

    print(
        "\nNOTE: these are REAL rows sampled from the dataset (one per "
        "class), not random noise. Since the final model trained on the "
        "full dataset, treat this as a mechanics demo, not a performance "
        "evaluation (see train_final_model.py's note)."
    )

    samples = sample_real_flows_per_class(n_per_class=1)
    true_labels = samples[TARGET_COLUMN].tolist()
    feature_rows = samples.drop(columns=[TARGET_COLUMN])

    print(f"\nScoring {len(samples)} real flows (one per class)...\n")
    correct = 0
    records = []
    for i in range(len(samples)):
        row = feature_rows.iloc[[i]]
        result = score_new_flow(row, model, feature_columns)
        true_class = CATEGORY_LABELS[true_labels[i]]
        is_match = result["detected_type"] == true_class
        match = "✓" if is_match else "✗"
        correct += is_match
        print(f"{match} True={true_class:15} predicted={result['detected_type']:15} "
              f"confidence={result['confidence']:.2f}  risk={result['risk_score']:5.1f}  severity={result['severity']}")
        records.append({
            "true_class": true_class, "predicted_class": result["detected_type"],
            "correct": is_match, "confidence": result["confidence"],
            "risk_score": result["risk_score"], "severity": result["severity"],
            "borderline": result["borderline"],
        })

    print(f"\n{correct}/{len(samples)} correctly classified in this small demo sample.")

    df = pd.DataFrame(records)
    df.to_csv(REPORTS_DIR / "phase2c_network_demo_results.csv", index=False)
    print(f"Saved to {REPORTS_DIR}/phase2c_network_demo_results.csv")
    return df


# --------------------------- Cloud log path ---------------------------------

def sample_real_log_events(n_per_type: int = 1, random_state: int = RANDOM_SEED) -> pd.DataFrame:
    """Pull real anomalous log events, one per injected anomaly type,
    plus one normal event for contrast."""
    if not CLOUD_LOGS_FILE.exists():
        raise FileNotFoundError(f"{CLOUD_LOGS_FILE} not found — run generate_cloud_logs.py first.")

    df = pd.read_parquet(CLOUD_LOGS_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    samples = []
    for atype in sorted(df[df["is_anomalous"]]["anomaly_type"].unique()):
        rows = df[df["anomaly_type"] == atype]
        samples.append(rows.sample(n=min(n_per_type, len(rows)), random_state=random_state))

    normal_rows = df[~df["is_anomalous"]]
    samples.append(normal_rows.sample(n=1, random_state=random_state))

    return pd.concat(samples, ignore_index=True)


def demo_cloud_log_path():
    print("\n" + "=" * 70)
    print("CLOUD LOG PATH (Phase 2b autoencoder -> risk score)")
    print("=" * 70)

    model = keras.models.load_model(MODELS_DIR / "cloud_log_autoencoder.keras")
    prep = joblib.load(MODELS_DIR / "cloud_log_autoencoder_preprocessing.joblib")
    mean, std = prep["mean"], prep["std"]
    global_threshold = prep["global_threshold"]
    per_type_thresholds = prep.get("per_type_thresholds", {})
    deploy_mode = prep.get("deploy_threshold_mode", "global")

    print(
        f"\nNOTE: these are REAL log events sampled from the simulated dataset "
        f"(one per injected anomaly type, plus one normal event). Anomaly TYPE "
        f"for severity weighting is inferred from event_type (a real-deployment-"
        f"realistic signal), not read from the ground-truth label — the true "
        f"label is shown separately for validation only. Deployed threshold "
        f"mode: {deploy_mode} (see train_anomaly_detector.py for why)."
    )

    samples = sample_real_log_events(n_per_type=1)
    features, _ = build_features(samples, prep["baselines"], encoder=prep["encoder"], fit_encoder=False)
    X = ((features - mean) / std).values.astype(np.float32)

    reconstructed = model.predict(X, verbose=0)
    errors = np.mean(np.square(X - reconstructed), axis=1)

    print(f"\nScoring {len(samples)} real log events...\n")
    records = []
    for i in range(len(samples)):
        row = samples.iloc[i]
        error = errors[i]
        threshold = global_threshold if deploy_mode == "global" else per_type_thresholds.get(row["event_type"], global_threshold)
        is_flagged = error > threshold

        inferred_type = EVENT_TYPE_TO_LIKELY_ANOMALY_TYPE.get(row["event_type"])
        true_type = row["anomaly_type"] if row["is_anomalous"] else "normal"

        if is_flagged and inferred_type:
            result = score_log_event(inferred_type, error, threshold)
            match = "✓" if inferred_type == true_type else ("~" if true_type == "normal" else "✗")
            print(f"{match} event_type={row['event_type']:14} true={true_type:22} "
                  f"inferred={inferred_type:22} error={error:.3f} (threshold={threshold:.3f})  "
                  f"risk={result['risk_score']:5.1f}  severity={result['severity']}")
            records.append({
                "event_type": row["event_type"], "true_type": true_type, "inferred_type": inferred_type,
                "inference_correct": inferred_type == true_type, "reconstruction_error": round(error, 3),
                "threshold": round(threshold, 3), "flagged": True,
                "risk_score": result["risk_score"], "severity": result["severity"],
                "borderline": result["borderline"],
            })
        else:
            flag_str = "not flagged" if not is_flagged else "flagged but no type mapping (api_call)"
            print(f"  event_type={row['event_type']:14} true={true_type:22} "
                  f"error={error:.3f} (threshold={threshold:.3f})  -> {flag_str}, risk=0.0 (Low)")
            records.append({
                "event_type": row["event_type"], "true_type": true_type, "inferred_type": None,
                "inference_correct": None, "reconstruction_error": round(error, 3),
                "threshold": round(threshold, 3), "flagged": is_flagged,
                "risk_score": 0.0, "severity": "Low", "borderline": False,
            })

    df = pd.DataFrame(records)
    df.to_csv(REPORTS_DIR / "phase2c_cloud_log_demo_results.csv", index=False)
    print(f"\nSaved to {REPORTS_DIR}/phase2c_cloud_log_demo_results.csv")
    return df


# --------------------------- Fusion (worked example) ------------------------

def demo_fusion():
    print("\n" + "=" * 70)
    print("FUSION DEMONSTRATION (worked example — see risk_scoring.py docstring")
    print("for why this is illustrative, not a literal join of the two datasets)")
    print("=" * 70)

    scenario_network = score_network_event("Botnet", 0.72)
    scenario_log = score_log_event("resource_abuse", reconstruction_error=0.95, threshold=0.4)

    print(f"\nScenario: a host shows Botnet-like network traffic AND anomalous")
    print(f"resource-provisioning activity in its cloud logs within the same window.\n")
    print(f"  Network signal alone:  {scenario_network['risk_score']:5.1f}  ({scenario_network['severity']})")
    print(f"  Log signal alone:      {scenario_log['risk_score']:5.1f}  ({scenario_log['severity']})")

    fused = fuse_risk(scenario_network, scenario_log)
    print(f"  Fused (corroborated):  {fused['fused_score']:5.1f}  ({fused['fused_severity']})")
    print(f"\n  {fused['rationale']}")

    df = pd.DataFrame([{
        "network_score": scenario_network["risk_score"], "network_severity": scenario_network["severity"],
        "log_score": scenario_log["risk_score"], "log_severity": scenario_log["severity"],
        "fused_score": fused["fused_score"], "fused_severity": fused["fused_severity"],
        "escalated": fused["escalated"],
    }])
    df.to_csv(REPORTS_DIR / "phase2c_fusion_demo_result.csv", index=False)
    return df


def demo():
    demo_network_path()
    demo_cloud_log_path()
    demo_fusion()


if __name__ == "__main__":
    demo()
