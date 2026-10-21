"""
Phase 4 — detector, deployable bundle, protocol helpers and evaluation.

DETECTOR: an autoencoder trained ONLY on normal behaviour (same idea as
train_anomaly_detector.py: 16-8-16 bottleneck, reconstruction error =
anomaly score) implemented with scikit-learn's MLPRegressor so the whole
Phase 4 stack runs without TensorFlow. Numbers from this detector are
therefore NOT directly comparable to the Keras results in the Phase 2b
reports; all Phase 4 comparisons (single vs temporal, generator A vs B)
use this same detector, so they are comparable with each other.

PROTOCOL (see docs/phase4_improvements_writeup.md):
  * fit on TRAIN normal data only;
  * the alert threshold is a percentile of the error on NORMAL rows of the
    DEV window; the percentile is the only thing chosen using attack data,
    and only from the dev generator;
  * TEST window of the dev generator and of the held-out generator are
    evaluated with that frozen threshold.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from temporal_features import (RATIO_WINDOW_COLS, RAW_WINDOW_COLS, UserBaselines, StatefulFeatureStore,
                               build_feature_frame, compute_window_counts, feature_names, fit_baselines)

PERCENTILE_GRID = (95.0, 97.5, 99.0, 99.5, 99.9)
Z_CLIP = 25.0

# Heavy-tailed, non-negative count/ratio features are log1p-transformed BEFORE
# z-scoring. Found while debugging: only ~5% of users ever create VMs, so the
# raw instances ratio has a training std of ~0.1 and an ordinary admin VM
# create sat 25 sigma out, which pushed the alert threshold above genuinely
# huge provisioning events. Applied to every feature set, so comparisons stay fair.
LOG_FEATURES = ["bytes_ratio_to_baseline", "instances_ratio_to_baseline", "resource_count"] + [
    c for c in RAW_WINDOW_COLS + RATIO_WINDOW_COLS]


class AutoencoderDetector:
    def __init__(self, hidden=(16, 8, 16), seed=0, max_iter=40, score_mode="mean", topk=3):
        """score_mode "mean": mean squared reconstruction error (Phase 2b style).
        score_mode "topk": each feature's squared error is first divided by
        that feature's typical error on the fit data, then the mean of the
        `topk` largest values is used — so one strongly deviant feature is
        not diluted by many normal ones."""
        self.hidden, self.seed, self.max_iter = hidden, seed, max_iter
        self.score_mode, self.topk = score_mode, topk

    def fit(self, X: pd.DataFrame):
        self.columns = list(X.columns)
        self._log_idx = [i for i, c in enumerate(self.columns) if c in LOG_FEATURES]
        A = self._prep(X.values.astype(np.float64))
        self.mean = A.mean(axis=0)
        self.std = np.maximum(A.std(axis=0), 0.05)
        Z = self._z(A)
        self.net = MLPRegressor(hidden_layer_sizes=self.hidden, activation="relu", solver="adam",
                                batch_size=256, max_iter=self.max_iter, early_stopping=True,
                                validation_fraction=0.1, n_iter_no_change=5, random_state=self.seed)
        self.net.fit(Z, Z)
        sub = Z[np.random.RandomState(self.seed).choice(len(Z), size=min(20000, len(Z)), replace=False)]
        self.feat_scale = np.maximum(((sub - self.net.predict(sub)) ** 2).mean(axis=0), 1e-2)
        return self

    def _prep(self, A):
        A = A.copy()
        A[:, self._log_idx] = np.log1p(np.clip(A[:, self._log_idx], 0, None))
        return A

    def _z(self, A):
        return np.clip((A - self.mean) / self.std, -Z_CLIP, Z_CLIP)

    def _sq(self, X: pd.DataFrame):
        Z = self._z(self._prep(X[self.columns].values.astype(np.float64)))
        return (Z - self.net.predict(Z)) ** 2, Z

    def score(self, X: pd.DataFrame) -> np.ndarray:
        sq = self._sq(X)[0]
        if self.score_mode == "topk":
            scaled = sq / self.feat_scale
            return np.sort(scaled, axis=1)[:, -self.topk:].mean(axis=1)
        return sq.mean(axis=1)

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-feature squared reconstruction error (rows x features)."""
        return self._sq(X)[0]


# ---------------------------------------------------------------------
# Attack-type attribution from feature contributions
# (a real detector does not know the attack type; the risk layer needs one)
# ---------------------------------------------------------------------
TYPE_FEATURE_GROUPS = {
    "credential_compromise": ["failed_logins_last_5min", "failed_logins_last_1hr", "outcome_failure",
                              "unique_regions_last_1hr", "is_foreign_region", "event_type_login"],
    "privilege_escalation": ["event_type_admin_action", "role_mismatch", "admin_actions_last_1hr",
                             "admin_actions_last_24hr"],
    "data_exfiltration": ["bytes_ratio_to_baseline", "bytes_transferred_last_1hr", "bytes_1hr_ratio",
                          "resource_is_novel", "resource_count", "file_accesses_last_1hr",
                          "unique_resources_last_1hr", "event_type_file_access"],
    "resource_abuse": ["instances_ratio_to_baseline", "instances_created_last_1hr", "vm_creations_last_1hr",
                       "vm_creations_last_24hr", "event_type_vm_create"],
}


def infer_attack_type(contrib_row: np.ndarray, columns: list) -> str:
    idx = {c: i for i, c in enumerate(columns)}
    best, best_v = "credential_compromise", -1.0
    for t, feats in TYPE_FEATURE_GROUPS.items():
        v = sum(contrib_row[idx[f]] for f in feats if f in idx)
        if v > best_v:
            best, best_v = t, v
    return best


def top_features(contrib_row: np.ndarray, raw_row: pd.Series, k=3) -> list:
    total = float(contrib_row.sum()) or 1.0
    order = np.argsort(contrib_row)[::-1][:k]
    cols = list(raw_row.index)
    return [{"feature": cols[i], "value": round(float(raw_row.iloc[i]), 3),
             "share": round(float(contrib_row[i]) / total, 3)} for i in order]


# ---------------------------------------------------------------------
# Deployable bundle
# ---------------------------------------------------------------------
@dataclass
class DetectorBundle:
    detector: AutoencoderDetector
    baselines: UserBaselines
    feature_set: str
    threshold: float
    percentile: float
    meta: dict = field(default_factory=dict)

    def features_for_events(self, df: pd.DataFrame, windows=None) -> pd.DataFrame:
        return build_feature_frame(df, self.baselines, self.feature_set, windows)


# ---------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------
def attack_context_mask(df: pd.DataFrame, after_s: float = 3600.0) -> np.ndarray:
    """True for NORMAL-labelled rows that sit inside an incident: the benign
    precursor row of an incident, or any normal event of an attacked user
    between the incident's first event and `after_s` seconds after its last.
    Window features correctly mark these as unusual, so counting them as
    false positives would punish the behaviour we want. They are excluded
    from precision / false-alarm figures and reported separately."""
    ts = df["timestamp"].values.astype("datetime64[ns]").astype("int64")
    y = df["is_anomalous"].values.astype(bool)
    ctx = (~y) & (df["incident_id"].values != "")
    if y.any():
        users = df["user_id"].values
        pos_by_user = pd.Series(np.arange(len(df))).groupby(users).indices
        a = df[y]
        for _, g in a.groupby("incident_id"):
            u = g["user_id"].iloc[0]
            gi = g.index.values
            lo, hi = ts[gi].min(), ts[gi].max() + int(after_s * 1e9)
            p = pos_by_user[u]
            ctx[p[(ts[p] >= lo) & (ts[p] <= hi) & ~y[p]]] = True
    return ctx


def calibrated_threshold(calib_errors: np.ndarray, percentile: float) -> float:
    return float(np.percentile(calib_errors, percentile))


def best_percentile(errors_dev, y_dev, calib_errors, ignore=None, grid=PERCENTILE_GRID):
    """Pick the percentile of CLEAN-CALIBRATION-WEEK normal errors that
    maximises event-level F1 on the dev window. Returns (percentile, threshold)."""
    keep = np.ones(len(errors_dev), bool) if ignore is None else ~ignore
    errors_dev, y_dev = errors_dev[keep], y_dev[keep]
    best = (grid[0], calibrated_threshold(calib_errors, grid[0]), -1.0)
    for p in grid:
        thr = calibrated_threshold(calib_errors, p)
        flagged = errors_dev > thr
        tp = (flagged & y_dev).sum()
        prec = tp / max(flagged.sum(), 1)
        rec = tp / max(y_dev.sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        if f1 > best[2]:
            best = (p, thr, f1)
    return best[0], best[1]


def evaluate_flags(df: pd.DataFrame, flagged: np.ndarray, ignore: np.ndarray = None) -> dict:
    """Event-level and incident-level metrics on one window.
    `df` must carry is_anomalous / anomaly_type / attack_variant / incident_id.
    `ignore` (see attack_context_mask) removes attack-context normal rows
    from the false-positive accounting; how many of them were flagged is
    reported as `context_flagged`."""
    y = df["is_anomalous"].values.astype(bool)
    ign = np.zeros(len(df), bool) if ignore is None else ignore
    tp = int((flagged & y).sum())
    fp = int((flagged & ~y & ~ign).sum())
    fn = int((~flagged & y).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    n_norm = int((~y & ~ign).sum())

    a = df[y].assign(flagged=flagged[y])
    inc = a.groupby("incident_id").agg(flagged=("flagged", "max"), anomaly_type=("anomaly_type", "first"),
                                       attack_variant=("attack_variant", "first"))
    overall = {"precision": prec, "recall": rec, "f1": f1,
               "incident_recall": float(inc["flagged"].mean()) if len(inc) else np.nan,
               "fp_per_1k_normal": 1000.0 * fp / max(n_norm, 1), "n_incidents": int(len(inc)),
               "context_flagged": int((flagged & ign).sum())}

    per_variant = []
    for (atype, var), grp in a.groupby(["anomaly_type", "attack_variant"]):
        ig = inc[(inc["anomaly_type"] == atype) & (inc["attack_variant"] == var)]
        per_variant.append({"anomaly_type": atype, "attack_variant": var, "n_incidents": int(len(ig)),
                            "incident_recall": float(ig["flagged"].mean()), "event_recall": float(grp["flagged"].mean())})
    return {"overall": overall, "per_variant": per_variant}


def type_attribution_accuracy(detector, X: pd.DataFrame, df: pd.DataFrame, flagged: np.ndarray) -> float:
    """Of the flagged TRUE attack events, how often does feature-contribution
    attribution name the right scenario?"""
    m = flagged & df["is_anomalous"].values.astype(bool)
    if m.sum() == 0:
        return float("nan")
    C = detector.contributions(X[m])
    pred = [infer_attack_type(c, detector.columns) for c in C]
    return float(np.mean(np.array(pred) == df.loc[m, "anomaly_type"].values))
