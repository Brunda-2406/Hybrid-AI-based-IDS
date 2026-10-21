"""
Tests for the Phase 4 improvements. Plain asserts; runs with either
    python test_improvements.py      or      pytest test_improvements.py
(about 30 seconds: it builds a small 60-user dataset and a tiny detector).
"""
import json
import threading
import urllib.error
import urllib.request
import warnings

import numpy as np
import pandas as pd

from attack_generators import ATTACK_TYPES, GENERATORS, variant_names
from detector_v2 import AutoencoderDetector, DetectorBundle, attack_context_mask, evaluate_flags
from generate_cloud_logs_v2 import V2_COLUMNS, build_paired_datasets, window_masks
from realtime_platform import Platform, serve
from rt_alert_store import AlertStore
from rt_scorer import incident_risk, normalise_event
from temporal_features import (RAW_WINDOW_COLS, StatefulFeatureStore, build_feature_frame, compute_window_counts,
                               feature_names, fit_baselines)

warnings.filterwarnings("ignore")
_CACHE = {}


def data():
    if "d" not in _CACHE:
        _CACHE["d"] = build_paired_datasets(60, 60, 0.05, 7)
    return _CACHE["d"]


def bundle():
    if "b" not in _CACHE:
        _, dfs = data()
        A = dfs["A"]
        m = window_masks(A)
        bl = fit_baselines(A[m["train"]])
        X = build_feature_frame(A, bl, "temporal")
        det = AutoencoderDetector(seed=0, max_iter=10, score_mode="topk").fit(X[m["fit"]])
        thr = float(np.percentile(det.score(X[m["calib"]]), 99.5))
        _CACHE["b"] = DetectorBundle(det, bl, "temporal", thr, 99.5, meta={"n_users": 60, "n_days": 60, "attack_rate": 0.05, "seed": 7})
    return _CACHE["b"]


# ---------------------------------------------------------------- generators
def test_every_variant_is_labelled_and_realistic():
    users, dfs = data()
    for fam in ("A", "B"):
        a = dfs[fam][dfs[fam]["is_anomalous"]]
        assert set(a["anomaly_type"]) <= set(ATTACK_TYPES)
        assert (a["generator_family"] == fam).all() and (a["incident_id"] != "").all()
        assert not a["attack_variant"].eq("none").any()
    for fam in GENERATORS:
        for t in ATTACK_TYPES:
            assert len(variant_names(fam, t)) >= 3
    assert len(variant_names("A", "data_exfiltration")) == len(variant_names("B", "data_exfiltration")) == 4


def test_generators_are_paired_and_share_normal_behaviour():
    _, dfs = data()
    nA, nB = (dfs[f][~dfs[f]["is_anomalous"]] for f in "AB")
    key = ["timestamp", "user_id", "event_type", "source_region", "outcome"]
    # incident-precursor rows differ by family, everything else about normal behaviour is identical
    nA, nB = nA[nA["incident_id"] == ""], nB[nB["incident_id"] == ""]
    assert len(nA) > 0 and nA[key].reset_index(drop=True).equals(nB[key].reset_index(drop=True))
    sA = dfs["A"][dfs["A"]["is_anomalous"]].groupby("incident_id")[["user_id", "anomaly_type"]].first()
    sB = dfs["B"][dfs["B"]["is_anomalous"]].groupby("incident_id")[["user_id", "anomaly_type"]].first()
    assert len(sA) == len(sB)
    assert (sA["user_id"].values == sB["user_id"].values).all() and (sA["anomaly_type"].values == sB["anomaly_type"].values).all()


def test_no_attacks_in_training_or_calibration_window():
    _, dfs = data()
    for df in dfs.values():
        m = window_masks(df)
        assert not df.loc[m["train"], "is_anomalous"].any()
        assert (m["fit"] & m["calib"]).sum() == 0 and (m["calib"] | m["fit"]).sum() == m["train"].sum()


def test_normal_failed_logins_exist_so_failure_is_not_a_label():
    _, dfs = data()
    n = dfs["A"][~dfs["A"]["is_anomalous"]]
    assert ((n["event_type"] == "login") & (n["outcome"] == "failure")).sum() > 0


# ---------------------------------------------------------------- features
def test_windows_are_causal():
    _, dfs = data()
    d = dfs["B"].iloc[:8000]
    full = compute_window_counts(d)
    cut = compute_window_counts(d.iloc[:3000])
    assert np.allclose(full.iloc[:3000].values, cut.values)


def test_stream_batch_parity():
    _, dfs = data()
    d = dfs["B"].iloc[:6000]
    batch = compute_window_counts(d)[RAW_WINDOW_COLS].values
    st = StatefulFeatureStore()
    stream = pd.DataFrame([st.update(r) for r in d.to_dict("records")])[RAW_WINDOW_COLS].values
    assert np.allclose(batch, stream, atol=1e-9)


def test_feature_sets_and_baselines_are_train_only():
    _, dfs = data()
    A = dfs["A"]
    m = window_masks(A)
    bl = fit_baselines(A[m["train"]])
    s, t = (build_feature_frame(A.iloc[:500], bl, fs) for fs in ("single", "temporal"))
    assert list(s.columns) == feature_names("single") and list(t.columns) == feature_names("temporal")
    assert set(s.columns) < set(t.columns) and not t.isna().any().any()
    # a resource only ever touched in the dev/test window is novel for that user
    assert all(u in set(A.loc[m["train"], "user_id"]) for u in bl.resources)


def test_attack_context_excluded_from_false_positives():
    _, dfs = data()
    d = dfs["A"][window_masks(dfs["A"])["test"]].reset_index(drop=True)
    ctx = attack_context_mask(d)
    assert ctx.sum() > 0 and not (ctx & d["is_anomalous"].values).any()
    flagged = d["is_anomalous"].values | ctx          # flag every attack row and every context row
    r = evaluate_flags(d, flagged, ctx)["overall"]
    assert r["fp_per_1k_normal"] == 0 and r["recall"] == 1.0 and r["context_flagged"] == ctx.sum()


# ---------------------------------------------------------------- alert store
def _risk(t="data_exfiltration", s=50.0):
    return {"detected_type": t, "risk_score": s}


def test_alert_store_merges_by_user_and_gap_and_reopens_on_escalation():
    st = AlertStore(merge_gap_minutes=30)
    kw = dict(error=5.0, threshold=1.0, top_features=[], raw_event={}, incident_risk_fn=incident_risk)
    a = st.record_flagged_event(user_id="u1", event_ts="2026-02-10T10:00:00", event_risk=_risk(s=40.0), **kw)
    b = st.record_flagged_event(user_id="u1", event_ts="2026-02-10T10:20:00", event_risk=_risk(s=40.0), **kw)
    c = st.record_flagged_event(user_id="u1", event_ts="2026-02-10T12:00:00", event_risk=_risk(s=40.0), **kw)   # > 30 min later
    d = st.record_flagged_event(user_id="u2", event_ts="2026-02-10T10:05:00", event_risk=_risk(s=40.0), **kw)
    assert a == b and c != a and d != a
    assert st.get_alert(a)["event_count"] == 2
    st.apply_action(a, "acknowledge", "me", "looking")
    for k in range(6):   # more activity raises the roll-up severity -> alert re-opens
        st.record_flagged_event(user_id="u1", event_ts=f"2026-02-10T10:{21 + k}:00", event_risk=_risk(s=45.0), **kw)
    al = st.get_alert(a)
    assert al["status"] == "open" and al["reopened"] >= 1
    assert [x["action"] for x in al["actions"]] == ["acknowledge"]
    try:
        st.apply_action(a, "delete-everything")
        assert False
    except ValueError:
        pass


def test_sql_injection_in_user_id_is_inert():
    st = AlertStore()
    st.record_flagged_event(user_id="x'; DROP TABLE alerts;--", event_ts="2026-02-10T10:00:00", event_risk=_risk(),
                            error=2.0, threshold=1.0, top_features=[], raw_event={}, incident_risk_fn=incident_risk)
    assert len(st.list_alerts()) == 1


# ---------------------------------------------------------------- platform / API
def _call(method, url, payload=None, key=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode() if payload is not None else None, method=method,
                                 headers={"Content-Type": "application/json", **({"X-API-Key": key} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_platform_end_to_end_validation_auth_and_actions():
    _, dfs = data()
    plat = Platform(bundle(), api_key="s3cret").start()
    srv = serve(plat, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _call("GET", base + "/health")[0] == 200
        assert _call("GET", base + "/alerts")[0] == 401                          # key required
        assert _call("GET", base + "/alerts", key="wrong")[0] == 401
        assert _call("POST", base + "/events", {"user_id": "u", "event_type": "nope", "timestamp": "2026-01-01"}, "s3cret")[0] == 400
        assert _call("POST", base + "/events", {"user_id": "u", "event_type": "login", "timestamp": "garbage"}, "s3cret")[0] == 400
        assert _call("POST", base + "/events", {"user_id": "u", "event_type": "file_access", "timestamp": "2026-01-01",
                                                "bytes_transferred": -5}, "s3cret")[0] == 400
        # replay a stretch of the test window that contains incidents
        d = dfs["B"]
        w = d[window_masks(d)["test"]].iloc[:2500]
        from event_simulator import to_payload
        for i in range(0, len(w), 250):
            code, r = _call("POST", base + "/events", [to_payload(x) for x in w.iloc[i:i + 250].to_dict("records")], "s3cret")
            assert code == 202 and r["invalid"] == 0
        assert plat.drain(120)
        code, m = _call("GET", base + "/metrics", key="s3cret")
        assert code == 200 and m["events_processed"] == len(w) and m["worker_errors"] == 0
        code, al = _call("GET", base + "/alerts?limit=5", key="s3cret")
        assert code == 200 and al["count"] > 0
        aid = al["alerts"][0]["id"]
        code, r = _call("POST", f"{base}/alerts/{aid}/action", {"action": "contain", "analyst": "t", "note": "x"}, "s3cret")
        assert code == 200 and r["status"] == "contained" and r["actions"][0]["analyst"] == "t"
        assert _call("POST", f"{base}/alerts/{aid}/action", {"action": "bogus"}, "s3cret")[0] == 400
        assert _call("GET", base + "/alerts/999999", key="s3cret")[0] == 404
        assert _call("GET", base + "/alerts?limit=abc", key="s3cret")[0] == 400
    finally:
        srv.shutdown()
        plat.stop()


def test_normalise_event_rejects_bad_values():
    for bad in ({}, {"user_id": "u"}, {"user_id": "u", "event_type": "login"},
                {"user_id": "u", "event_type": "login", "timestamp": "2026-01-01", "outcome": "maybe"},
                {"user_id": "u", "event_type": "vm_create", "timestamp": "2026-01-01", "instance_count": float("nan")}):
        try:
            normalise_event(bad)
            assert False, bad
        except ValueError:
            pass
    ok = normalise_event({"user_id": "u", "event_type": "login", "timestamp": "2026-01-01T10:00:00Z"})
    assert ok["outcome"] == "success" and "+" not in ok["timestamp"] and ok["timestamp"].endswith("10:00:00")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"\n{len(tests)} tests passed")
