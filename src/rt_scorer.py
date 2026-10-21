"""
Phase 4 / Improvement 4 — Feature Engineering → Anomaly Detector → Risk
Engine, for ONE event at a time.

    raw event ──► validate/normalise
              ──► StatefulFeatureStore   (rolling per-user windows)
              ──► feature frame          (same builder as training)
              ──► AutoencoderDetector    (reconstruction error vs threshold)
              ──► attack-type attribution (from per-feature error contributions)
              ──► Risk Engine            (risk_scoring.score_log_event + incident roll-up)
              ──► AlertStore

The detector never sees ground-truth labels. Events from the simulator
may carry `_truth` (a label used only to evaluate the demo); it is stored
next to the alert and is never used for scoring.

Incident roll-up (HEURISTIC, not validated like the Phase 3 weights): the
alert's risk is the highest event risk plus +3 per additional flagged event
(max +15) plus +5 if more than one scenario type was seen, capped at 100.
"""
import math
import time

import pandas as pd

from detector_v2 import DetectorBundle, infer_attack_type, top_features
from risk_scoring import is_borderline, recommended_action, score_log_event, severity_tier
from rt_alert_store import AlertStore
from temporal_features import StatefulFeatureStore

EVENT_TYPES = {"login", "api_call", "file_access", "vm_create", "admin_action"}
STR_FIELDS = ("user_id", "role", "event_type", "source_region", "outcome", "resource", "requested_role", "session_id")
NUM_FIELDS = ("resource_count", "bytes_transferred", "instance_count")
OUTCOMES = {"success", "failure"}


def normalise_event(raw: dict) -> dict:
    """Validate and coerce an incoming event. Raises ValueError on bad input."""
    if not isinstance(raw, dict):
        raise ValueError("event must be a JSON object")
    ev = {}
    for k in STR_FIELDS:
        v = raw.get(k)
        ev[k] = None if v is None else str(v)[:64]
    if not ev["user_id"]:
        raise ValueError("user_id is required")
    if ev["event_type"] not in EVENT_TYPES:
        raise ValueError(f"event_type must be one of {sorted(EVENT_TYPES)}")
    ev["outcome"] = ev["outcome"] or "success"
    if ev["outcome"] not in OUTCOMES:
        raise ValueError("outcome must be 'success' or 'failure'")
    ts = raw.get("timestamp")
    if ts is None:
        raise ValueError("timestamp is required (ISO-8601)")
    try:
        t = pd.Timestamp(ts)
        if t is pd.NaT:
            raise ValueError
        if t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        ev["timestamp"] = t.isoformat()
    except (ValueError, TypeError):
        raise ValueError("timestamp is not a valid ISO-8601 value")
    for k in NUM_FIELDS:
        v = raw.get(k)
        if v is None:
            ev[k] = None
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{k} must be numeric")
        if f != f or f in (float("inf"), float("-inf")) or f < 0:
            raise ValueError(f"{k} must be a finite non-negative number")
        ev[k] = f
    if ev["role"] is None:
        ev["role"] = "developer"
    return ev


def compress_error(error: float, threshold: float) -> float:
    """Top-k scaled errors span orders of magnitude, but Phase 3's
    score_log_event saturates at 3x threshold, which made nearly every alert
    'Critical'. Feed it a log-compressed error instead: 1x threshold -> no
    confidence, 10x -> half, 100x or more -> full. (Engineering heuristic.)"""
    ratio = max(error / threshold, 1.0) if threshold > 0 else 1.0
    return threshold * (1.0 + math.log10(ratio))


def incident_risk(max_event_risk: float, n_events: int, types: list) -> dict:
    bonus = min(15.0, 3.0 * (n_events - 1)) + (5.0 if len(types) > 1 else 0.0)
    score = round(min(100.0, max_event_risk + bonus), 1)
    sev = severity_tier(score)
    border = is_borderline(score)
    return {"risk_score": score, "severity": sev, "borderline": border,
            "recommended_action": recommended_action(sev, border)}


class ScoringPipeline:
    def __init__(self, bundle: DetectorBundle, store: AlertStore):
        self.bundle, self.store = bundle, store
        self.features = StatefulFeatureStore()
        self.processed = self.flagged = 0
        self.total_latency_s = 0.0

    def process(self, raw_event: dict, truth=None) -> dict:
        t0 = time.perf_counter()
        ev = normalise_event(raw_event)
        windows = self.features.update(ev)
        df = pd.DataFrame([ev])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        X = self.bundle.features_for_events(df, pd.DataFrame([windows]))
        err = float(self.bundle.detector.score(X)[0])
        thr = self.bundle.threshold
        self.processed += 1
        result = {"user_id": ev["user_id"], "timestamp": ev["timestamp"], "error": err, "threshold": thr,
                  "flagged": err > thr, "alert_id": None}
        if result["flagged"]:
            C = self.bundle.detector.contributions(X)[0]
            atype = infer_attack_type(C, self.bundle.detector.columns)
            risk = score_log_event(atype, compress_error(err, thr), thr)
            alert_id = self.store.record_flagged_event(
                user_id=ev["user_id"], event_ts=ev["timestamp"], event_risk=risk, error=err, threshold=thr,
                top_features=top_features(C, X.iloc[0]), raw_event=ev, incident_risk_fn=incident_risk, truth=truth)
            self.flagged += 1
            result.update(alert_id=alert_id, detected_type=atype, event_risk=risk["risk_score"])
        self.total_latency_s += time.perf_counter() - t0
        return result

    def metrics(self) -> dict:
        n = max(self.processed, 1)
        return {"events_processed": self.processed, "events_flagged": self.flagged,
                "mean_latency_ms": round(1000 * self.total_latency_s / n, 2)}
