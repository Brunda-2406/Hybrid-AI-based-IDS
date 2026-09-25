"""
Risk-scoring layer (Phase 2c) — converts detection events from EITHER
Phase 2a (network flow classifier) or Phase 2b (cloud log anomaly
detector) into one consistent risk score (0-100) and severity tier.

IMPORTANT ARCHITECTURAL NOTE: Phase 2a's CIC-IDS2017 flows and Phase 2b's
simulated cloud logs are two independently generated datasets with no
shared entity key (no common user/host linking a specific flow to a
specific log event). "Hybrid" here does NOT mean row-level joining of
the two datasets — it means both detectors feed into ONE shared scoring
framework and severity taxonomy, so their outputs are comparable and can
be displayed/prioritized together on one dashboard (Phase 2d). The
fuse_risk() function demonstrates the escalation LOGIC using a worked
example, not a literal join of the real datasets — this is stated
explicitly here and should be stated explicitly in the report too.

Severity weights below are a priori judgments about real-world impact
(confidentiality/integrity/availability), not derived from the data —
documented with reasoning so they can be defended or revised.
"""

# --- Severity weights: network attack categories (Phase 2a) ---------------
# Reasoning: Infiltration and Botnet represent successful host compromise
# (highest impact — attacker has a foothold). DDoS/DoS disrupt availability
# at scale. Web Attack and Brute Force threaten confidentiality/integrity
# but are typically caught before full compromise. PortScan is
# reconnaissance — a precursor, not damage itself.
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

# --- Severity weights: cloud log anomaly types (Phase 2b) ------------------
# Reasoning: Data exfiltration is realized damage (confidentiality already
# lost). Privilege escalation is a direct step toward full compromise.
# Credential compromise is the entry point — serious, but often precedes
# worse outcomes rather than being the worst outcome itself. Resource
# abuse mainly costs money/performance, not confidentiality.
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

# CONFIDENCE FLOOR — fixes a real design issue found during validation:
# multiplying severity_weight * confidence directly means low confidence
# can fully suppress even a maximally severe attack type's score. Tested
# case that surfaced this: Infiltration (weight 0.90) detected at only
# 40% confidence scored 36.0 (Medium) — the SAME tier as PortScan (weight
# 0.30, low-stakes reconnaissance) detected at 95% confidence (28.5). An
# analyst triaging by severity tier alone would treat these as equally
# urgent, which risks burying alerts for the category that most needs
# attention — Infiltration already has the weakest detection reliability
# of any class (Phase 2a: 0.58-0.64 precision).
#
# Fix: rescale raw confidence into [CONFIDENCE_FLOOR, 1.0] before
# multiplying by severity weight. This keeps severe categories visible
# even under model uncertainty, while leaving low-severity categories'
# scores essentially unchanged (their low weight already caps them, so
# raising the confidence floor doesn't meaningfully inflate them — see
# validate_risk_weights.py for the before/after comparison).
CONFIDENCE_FLOOR = 0.5


def _effective_confidence(raw_confidence: float) -> float:
    return CONFIDENCE_FLOOR + (1 - CONFIDENCE_FLOOR) * raw_confidence


def severity_tier(risk_score: float) -> str:
    for threshold, label in SEVERITY_TIERS:
        if risk_score >= threshold:
            return label
    return "Low"


# BORDERLINE FLAGGING — added after sensitivity analysis found that
# 18.6% of severity tier assignments flip under +/-15% weight
# perturbation (see validate_risk_weights.py), with most flips occurring
# for scores within a few points of a tier boundary. Rather than treat
# a hard cutoff as exact when it isn't, flag scores this close to a
# boundary so a dashboard/analyst can apply extra scrutiny instead of
# trusting the tier label at face value — the same practice real
# risk/credit-scoring systems use around decision thresholds.
BORDERLINE_MARGIN = 3.0


def is_borderline(risk_score: float) -> bool:
    return any(abs(risk_score - threshold) <= BORDERLINE_MARGIN for threshold, _ in SEVERITY_TIERS if threshold > 0)


def score_network_event(predicted_class: str, confidence: float) -> dict:
    """Score a single Phase 2a classification result.

    Args:
        predicted_class: one of NETWORK_SEVERITY_WEIGHTS' keys
        confidence: model's predicted probability for that class (0-1)
    """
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
    """Score a single Phase 2b anomaly detection result.

    Autoencoders don't produce a natural 0-1 confidence the way a
    classifier's softmax does — instead we derive a pseudo-confidence
    from how far reconstruction error exceeds the flagging threshold.
    An error right at the threshold is barely-anomalous (pseudo-
    confidence near 0); an error at 3x the threshold is confidently
    anomalous (capped at 1.0, since arbitrarily large errors shouldn't
    imply arbitrarily more certainty).

    Args:
        anomaly_type: one of LOG_SEVERITY_WEIGHTS' keys (the type the
            event resembles most, e.g. from which event_type it is —
            see cloud_log_features.py for how these map to event types)
        reconstruction_error: this event's reconstruction error
        threshold: the threshold that was used to flag it (global or
            per-event-type, per train_anomaly_detector.py's
            DEPLOY_THRESHOLD_MODE)
    """
    if anomaly_type not in LOG_SEVERITY_WEIGHTS:
        raise ValueError(f"Unknown anomaly type: {anomaly_type!r}")

    excess_ratio = reconstruction_error / threshold if threshold > 0 else 0
    pseudo_confidence = min(1.0, max(0.0, (excess_ratio - 1.0) / 2.0))  # 1x threshold -> 0.0, 3x -> 1.0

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
    """Demonstrate risk fusion when both a network signal AND a log signal
    point to the same conceptual entity within the same time window.

    NOTE: this is a worked-example function, not something applied to a
    real joined dataset (see module docstring) — Phase 2a and 2b's real
    data has no shared key. This shows the INTENDED escalation logic:
    corroborating evidence across both detection paths increases
    confidence beyond either signal alone, since independent detectors
    agreeing is stronger evidence than either one alone — while an
    isolated single-source alert (the far more common case, given how
    rare true positives are in either stream) is NOT escalated, avoiding
    alert fatigue on uncorroborated signals.
    """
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
