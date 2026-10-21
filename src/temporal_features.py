"""
Phase 4 / Improvement 2 — stronger temporal behaviour.

Phase 2b asks only: "is THIS event unusual for this user?".
This module also asks: "has something unusual been happening to this
user RECENTLY?" via causal rolling-window features per user:

    failed_logins_last_5min / _1hr      events_last_1hr (+ ratio to baseline)
    bytes_transferred_last_1hr (+ ratio) unique_regions_last_1hr
    unique_resources_last_1hr           vm_creations_last_1hr / _24hr
    instances_created_last_1hr          admin_actions_last_1hr / _24hr
    file_accesses_last_1hr

CAUSALITY: the window for an event at time t covers events of the same
user in (t - W, t] — never the future. The test
`test_improvements.py::test_windows_are_causal` checks that truncating the
stream does not change earlier rows.

TWO IMPLEMENTATIONS, ONE DEFINITION:
  * compute_window_counts(df)     — vectorised, for training/evaluation.
  * StatefulFeatureStore.update() — one event at a time, for the live
    pipeline (Improvement 4). A parity test asserts they agree.

Feature sets (so the benefit of windows can be measured, not assumed):
  "single"   — the Phase 2b event-level features, plus three event-level
               features needed by the new attack variants (resource
               novelty, role mismatch, resource_count). This is the fair
               baseline: it is NOT crippled.
  "temporal" — "single" + the window features.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cloud_log_features import KNOWN_CATEGORY_VALUES

NS = 1_000_000_000
W5, W1H, W24H = 300 * NS, 3600 * NS, 86400 * NS

RAW_WINDOW_COLS = [
    "failed_logins_last_5min", "failed_logins_last_1hr", "events_last_1hr", "bytes_transferred_last_1hr",
    "unique_regions_last_1hr", "unique_resources_last_1hr", "vm_creations_last_1hr", "instances_created_last_1hr",
    "admin_actions_last_1hr", "file_accesses_last_1hr", "vm_creations_last_24hr", "admin_actions_last_24hr",
]
RATIO_WINDOW_COLS = ["events_ratio_1hr", "bytes_1hr_ratio"]
WINDOW_FEATURES = RAW_WINDOW_COLS + RATIO_WINDOW_COLS

SINGLE_NUMERIC = [
    "bytes_ratio_to_baseline", "instances_ratio_to_baseline", "hour_deviation", "is_foreign_region",
    "resource_is_novel", "role_mismatch", "resource_count",
]


def feature_names(feature_set: str) -> list:
    names = [f"{c}_{v}" for c, vals in KNOWN_CATEGORY_VALUES.items() for v in vals] + SINGLE_NUMERIC
    return names + WINDOW_FEATURES if feature_set == "temporal" else names


# ---------------------------------------------------------------------
# Baselines (fit on TRAIN normal data only)
# ---------------------------------------------------------------------
@dataclass
class UserBaselines:
    table: pd.DataFrame                     # index user_id: home_region, mean_bytes, mean_instances, typical_hour, events_per_hr
    resources: dict = field(default_factory=dict)   # user_id -> frozenset of resources seen in training
    global_defaults: dict = field(default_factory=dict)

    def lookup(self, user_ids) -> pd.DataFrame:
        b = self.table.reindex(pd.Index(user_ids))
        b["known"] = ~b["home_region"].isna().values
        for col, default in self.global_defaults.items():
            b[col] = b[col].fillna(default)
        return b.reset_index(drop=True)


def fit_baselines(train_normal: pd.DataFrame) -> UserBaselines:
    df = train_normal
    g = df.groupby("user_id")
    n_days = max(1.0, np.ceil((df["timestamp"].max() - df["timestamp"].min()) / pd.Timedelta(days=1)))
    table = pd.DataFrame({
        "home_region": g["source_region"].agg(lambda s: s.mode().iloc[0]),
        "mean_bytes": g["bytes_transferred"].mean(),
        "mean_instances": g["instance_count"].mean(),
        "typical_hour": g["timestamp"].agg(lambda s: float(s.dt.hour.median())),
        "events_per_hr": (g.size() / n_days / 8.0).clip(lower=0.25),
    })
    defaults = {
        "mean_bytes": float(df["bytes_transferred"].mean()),
        "mean_instances": 1.0,          # users who never create VMs: ratio denominators default to 1
        "typical_hour": 12.0,
        "events_per_hr": float(table["events_per_hr"].median()),
    }
    table["mean_instances"] = table["mean_instances"].fillna(0.0)
    res = df.dropna(subset=["resource"]).groupby("user_id")["resource"].agg(lambda s: frozenset(s.unique()))
    return UserBaselines(table=table, resources=res.to_dict(), global_defaults=defaults)


# ---------------------------------------------------------------------
# Batch window computation (causal)
# ---------------------------------------------------------------------
def compute_window_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Raw rolling counts for every row, per user, using only events at or
    before the row's own timestamp (ties are broken by row order)."""
    n = len(df)
    ts = df["timestamp"].values.astype("datetime64[ns]").astype("int64")
    et = df["event_type"].values
    is_fail = ((et == "login") & (df["outcome"].values == "failure")).astype(float)
    is_vm = (et == "vm_create").astype(float)
    is_admin = (et == "admin_action").astype(float)
    is_file = (et == "file_access").astype(float)
    byt = df["bytes_transferred"].fillna(0).values.astype(float)
    inst = df["instance_count"].fillna(0).values.astype(float)
    reg = df["source_region"].astype(str).values
    res = np.array([x if isinstance(x, str) else None for x in df["resource"].values], dtype=object)

    out = {c: np.zeros(n) for c in RAW_WINDOW_COLS}
    order = np.lexsort((np.arange(n), ts))
    codes, _ = pd.factorize(df["user_id"].values[order])
    groups = pd.Series(np.arange(n)).groupby(codes).indices

    def csum(a):
        return np.concatenate([[0.0], np.cumsum(a)])

    for pos in groups.values():
        idx = order[pos]
        t = ts[idx]
        m = len(idx)
        i = np.arange(m)
        l5, l1, l24 = (np.searchsorted(t, t - w, side="right") for w in (W5, W1H, W24H))

        def wsum(a, left):
            c = csum(a[idx])
            return c[i + 1] - c[left]

        out["failed_logins_last_5min"][idx] = wsum(is_fail, l5)
        out["failed_logins_last_1hr"][idx] = wsum(is_fail, l1)
        out["events_last_1hr"][idx] = i + 1 - l1
        out["bytes_transferred_last_1hr"][idx] = wsum(byt, l1)
        out["vm_creations_last_1hr"][idx] = wsum(is_vm, l1)
        out["instances_created_last_1hr"][idx] = wsum(inst, l1)
        out["admin_actions_last_1hr"][idx] = wsum(is_admin, l1)
        out["file_accesses_last_1hr"][idx] = wsum(is_file, l1)
        out["vm_creations_last_24hr"][idx] = wsum(is_vm, l24)
        out["admin_actions_last_24hr"][idx] = wsum(is_admin, l24)

        reg_l, res_l = reg[idx].tolist(), res[idx].tolist()
        ur, uq = np.zeros(m), np.zeros(m)
        for j in range(m):
            lo = l1[j]
            ur[j] = len(set(reg_l[lo:j + 1]))
            uq[j] = len({x for x in res_l[lo:j + 1] if x is not None})
        out["unique_regions_last_1hr"][idx] = ur
        out["unique_resources_last_1hr"][idx] = uq

    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------------
# Streaming window computation (same definition, one event at a time)
# ---------------------------------------------------------------------
class StatefulFeatureStore:
    """Per-user rolling history for the live pipeline. update(event)
    returns the same raw window counts compute_window_counts() would give
    that event if the stream had been processed in arrival order.

    Assumes events of one user arrive in non-decreasing time order (the
    pipeline's queue is FIFO). Older-than-latest events are still scored
    against the history that exists, but are not re-sorted."""

    def __init__(self):
        self._hist = {}

    def update(self, ev: dict) -> dict:
        t = int(pd.Timestamp(ev["timestamp"]).value)
        h = self._hist.setdefault(ev["user_id"], deque())
        while h and h[0][0] <= t - W24H:
            h.popleft()
        et, outcome = ev.get("event_type"), ev.get("outcome")
        b, ic = ev.get("bytes_transferred"), ev.get("instance_count")
        h.append((t, et == "login" and outcome == "failure", float(b) if b == b and b is not None else 0.0,
                  float(ic) if ic == ic and ic is not None else 0.0, str(ev.get("source_region")),
                  ev.get("resource") if isinstance(ev.get("resource"), str) else None,
                  et == "vm_create", et == "admin_action", et == "file_access"))
        r = {c: 0.0 for c in RAW_WINDOW_COLS}
        regs, ress = set(), set()
        for (ts_, fail, byt, inst, region, resource, vm, adm, fil) in h:
            if ts_ > t - W5 and fail:
                r["failed_logins_last_5min"] += 1
            if ts_ > t - W1H:
                r["events_last_1hr"] += 1
                r["failed_logins_last_1hr"] += fail
                r["bytes_transferred_last_1hr"] += byt
                r["instances_created_last_1hr"] += inst
                r["vm_creations_last_1hr"] += vm
                r["admin_actions_last_1hr"] += adm
                r["file_accesses_last_1hr"] += fil
                regs.add(region)
                if resource is not None:
                    ress.add(resource)
            r["vm_creations_last_24hr"] += vm
            r["admin_actions_last_24hr"] += adm
        r["unique_regions_last_1hr"], r["unique_resources_last_1hr"] = float(len(regs)), float(len(ress))
        return r


# ---------------------------------------------------------------------
# Feature assembly (shared by batch and streaming)
# ---------------------------------------------------------------------
def build_feature_frame(df: pd.DataFrame, bl: UserBaselines, feature_set: str = "temporal",
                        windows: pd.DataFrame = None) -> pd.DataFrame:
    if feature_set not in ("single", "temporal"):
        raise ValueError(feature_set)
    df = df.reset_index(drop=True)
    b = bl.lookup(df["user_id"].values)
    out = {}
    for col, vals in KNOWN_CATEGORY_VALUES.items():
        v = df[col].astype(str).values
        for val in vals:
            out[f"{col}_{val}"] = (v == val).astype(float)

    byt = df["bytes_transferred"].fillna(0).values.astype(float)
    ins = df["instance_count"].fillna(0).values.astype(float)
    mb = b["mean_bytes"].replace(0, 1).values
    mi = b["mean_instances"].replace(0, 1).values
    out["bytes_ratio_to_baseline"] = np.clip(byt / mb, 0, 200)
    out["instances_ratio_to_baseline"] = np.clip(ins / mi, 0, 200)
    hr = df["timestamp"].dt.hour.values.astype(float)
    d = np.abs(hr - b["typical_hour"].values)
    out["hour_deviation"] = np.minimum(d, 24 - d)
    out["is_foreign_region"] = ((df["source_region"].astype(str).values != b["home_region"].astype(str).values)
                                & b["known"].values).astype(float)
    novel = np.zeros(len(df))
    for k, (u, r) in enumerate(zip(df["user_id"].values, df["resource"].values)):
        if isinstance(r, str) and u in bl.resources:
            novel[k] = float(r not in bl.resources[u])
    out["resource_is_novel"] = novel
    rr = df["requested_role"]
    out["role_mismatch"] = (rr.notna() & (rr != df["role"])).values.astype(float)
    out["resource_count"] = np.clip(df["resource_count"].fillna(0).values.astype(float), 0, 500)

    if feature_set == "temporal":
        if windows is None:
            windows = compute_window_counts(df)
        w = windows.reset_index(drop=True)
        for c in RAW_WINDOW_COLS:
            out[c] = w[c].values
        out["events_ratio_1hr"] = np.clip(w["events_last_1hr"].values / b["events_per_hr"].values, 0, 100)
        out["bytes_1hr_ratio"] = np.clip(w["bytes_transferred_last_1hr"].values / mb, 0, 500)

    return pd.DataFrame(out)[feature_names(feature_set)]
