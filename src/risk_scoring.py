"""
Risk-scoring layer (Phase 2c) — converts detection events from EITHER
Phase 2a (network flow classifier) or Phase 2b (cloud log anomaly
detector) into one consistent risk score (0-100) and severity tier.

ARCHITECTURAL NOTE: Phase 2a's CIC-IDS2017 flows and Phase 2b's
simulated cloud logs are independently generated datasets with no
shared entity key. "Hybrid" means both detectors feed ONE shared
scoring framework — not a row-level join. fuse_risk() demonstrates the
escalation LOGIC using a worked example, not a literal join.
"""

NETWORK_SEVERITY_WEIGHTS = {
    "BENIGN": 0.0,
    "PortScan": 0.30,
    "Brute Force": 0.50,
    "Web Attack": 0.60,
    "DoS": 0.65,
    "DDoS": 0.70,
    "Botnet": 0.80,
    "Infiltration": 0.90,
}

LOG_SEVERITY_WEIGHTS = {
    "data_exfiltration": 0.95,
    "privilege_escalation": 0.90,
    "credential_compromise": 0.70,
    "resource_abuse": 0.55,
}

SEVERITY_TIERS = [
    (75, "Critical"),
    (50, "High"),
    (25, "Medium"),
    (0, "Low"),
]


def severity_tier(risk_score: float) -> str:
    for threshold, label in SEVERITY_TIERS:
        if risk_score >= threshold:
            return label
    return "Low"


# CONFIDENCE FLOOR — fixes a real design issue found during validation:
# multiplying severity_weight * confidence directly let low confidence
# fully suppress even the most severe attack type's score. Tested case:
# Infiltration (weight 0.90) at 40% confidence scored 36.0 (Medium) — the
# SAME tier as PortScan (weight 0.30) at 95% confidence (28.5).
CONFIDENCE_FLOOR = 0.5


def _effective_confidence(raw_confidence: float) -> float:
    return CONFIDENCE_FLOOR + (1 - CONFIDENCE_FLOOR) * raw_confidence


# BORDERLINE FLAGGING — added after sensitivity analysis found 18.6% of
# severity tier assignments flip under +/-15% weight perturbation, with
# most flips occurring for scores within a few points of a tier boundary.
BORDERLINE_MARGIN = 3.0


def is_borderline(risk_score: float) -> bool:
    return any(abs(risk_score - threshold) <= BORDERLINE_MARGIN for threshold, _ in SEVERITY_TIERS if threshold > 0)


RECOMMENDED_ACTIONS = {
    "Critical": "Immediate investigation required — treat as an active incident.",
    "High": "Investigate promptly — do not defer to routine review.",
    "Medium": "Monitor and review during normal triage; escalate if it recurs.",
    "Low": "No immediate action — log for visibility only.",
}


def recommended_action(severity: str, borderline: bool = False) -> str:
    base = RECOMMENDED_ACTIONS.get(severity, "No guidance available for this severity level.")
    if borderline:
        base += " (Score is near a tier boundary — confirm severity manually before deciding.)"
    return base


def score_network_event(predicted_class: str, confidence: float) -> dict:
    if predicted_class not in NETWORK_SEVERITY_WEIGHTS:
        raise ValueError(f"Unknown network category: {predicted_class!r}")

    weight = NETWORK_SEVERITY_WEIGHTS[predicted_class]
    effective_confidence = _effective_confidence(confidence)
    risk_score = round(weight * effective_confidence * 100, 1)

    return {
        "source": "network",
        "detected_type": predicted_class,
        "confidence": round(confidence, 3),
        "severity_weight": weight,
        "risk_score": risk_score,
        "severity": severity_tier(risk_score),
        "borderline": is_borderline(risk_score),
    }


def score_log_event(anomaly_type: str, reconstruction_error: float, threshold: float) -> dict:
    if anomaly_type not in LOG_SEVERITY_WEIGHTS:
        raise ValueError(f"Unknown anomaly type: {anomaly_type!r}")

    excess_ratio = reconstruction_error / threshold if threshold > 0 else 0
    pseudo_confidence = min(1.0, max(0.0, (excess_ratio - 1.0) / 2.0))

    weight = LOG_SEVERITY_WEIGHTS[anomaly_type]
    effective_confidence = _effective_confidence(pseudo_confidence)
    risk_score = round(weight * effective_confidence * 100, 1)

    return {
        "source": "cloud_log",
        "detected_type": anomaly_type,
        "confidence": round(pseudo_confidence, 3),
        "severity_weight": weight,
        "risk_score": risk_score,
        "severity": severity_tier(risk_score),
        "borderline": is_borderline(risk_score),
    }


def fuse_risk(network_event: dict, log_event: dict, escalation_bonus: float = 15.0) -> dict:
    base_score = max(network_event["risk_score"], log_event["risk_score"])
    fused_score = min(100.0, base_score + escalation_bonus)

    return {
        "network_component": network_event,
        "log_component": log_event,
        "fused_score": round(fused_score, 1),
        "fused_severity": severity_tier(fused_score),
        "escalated": fused_score > base_score,
        "rationale": (
            f"Corroborating signals: {network_event['detected_type']} (network) "
            f"and {log_event['detected_type']} (cloud log) both flagged for the "
            f"same entity/window — escalated by +{escalation_bonus} points beyond "
            f"the stronger single-source signal ({base_score})."
        ),
    }
