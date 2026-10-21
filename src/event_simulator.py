"""
Phase 4 / Improvement 4 — Cloud Event Simulator.

Replays a stretch of the TEST window of a v2 dataset into the platform's
POST /events API in event-time order. Because the detector keeps per-user
history and per-user baselines, the replay must use the SAME users the
detector was trained on: pass the same --users/--seed/--days/--rate that
train_temporal_detector.py used (the platform bundle records them in
bundle.meta; --model reads them from there).

Choose the attack generator with --family:
    A  development generator
    B  held-out generator (behaviour not used when the detector was tuned)

A warm-up period of ordinary events is sent first so rolling windows and
24-hour counters are populated before the replay window starts.

Each event carries `_truth` (anomaly_type/variant or "normal"). The
platform stores it next to alerts ONLY so the demo can report how well
alerts match what was injected; it is never used for scoring.

Run:  python event_simulator.py --url http://127.0.0.1:8780 --family B --start-day 50 --hours 24
"""
import argparse
import json
import time
import urllib.request
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd

from config import MODELS_DIR
from generate_cloud_logs import SIM_START
from generate_cloud_logs_v2 import build_paired_datasets

SEND_FIELDS = ["timestamp", "user_id", "role", "event_type", "source_region", "outcome", "resource",
               "resource_count", "bytes_transferred", "instance_count", "requested_role", "session_id"]


def build_stream(family, users, days, rate, seed, start_day, hours, warmup_hours=24):
    _, dfs = build_paired_datasets(users, days, rate, seed, families=(family,))
    df = dfs[family]
    t0 = SIM_START + timedelta(days=start_day)
    window = df[(df["timestamp"] >= t0 - timedelta(hours=warmup_hours)) & (df["timestamp"] < t0 + timedelta(hours=hours))]
    return window.reset_index(drop=True), t0


def to_payload(row) -> dict:
    ev = {}
    for k in SEND_FIELDS:
        v = row[k]
        if isinstance(v, pd.Timestamp):
            v = v.isoformat()
        elif isinstance(v, (np.floating, float)):
            v = None if v != v else float(v)
        elif v is None or (not isinstance(v, str) and pd.isna(v)):
            v = None
        ev[k] = v
    ev["_truth"] = f"{row['anomaly_type']}/{row['attack_variant']}" if row["is_anomalous"] else "normal"
    return ev


def post(url, payload, api_key=None):
    req = urllib.request.Request(url.rstrip("/") + "/events", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **({"X-API-Key": api_key} if api_key else {})})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def replay(stream: pd.DataFrame, url: str, batch=200, events_per_sec=0.0, api_key=None):
    sent = 0
    for i in range(0, len(stream), batch):
        chunk = [to_payload(r) for r in stream.iloc[i:i + batch].to_dict("records")]
        for attempt in range(20):                      # back off if the queue is full
            try:
                post(url, chunk, api_key)
                break
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                time.sleep(0.25)
        sent += len(chunk)
        if events_per_sec > 0:
            time.sleep(len(chunk) / events_per_sec)
    return sent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8780")
    ap.add_argument("--model", default=str(MODELS_DIR / "cloud_log_temporal_detector.joblib"))
    ap.add_argument("--family", choices=["A", "B"], default="B")
    ap.add_argument("--start-day", type=int, default=50)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--warmup-hours", type=int, default=24)
    ap.add_argument("--rate", type=float, default=0.0, help="events/sec pacing (0 = as fast as possible)")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    meta = joblib.load(a.model).meta
    stream, _ = build_stream(a.family, meta["n_users"], meta["n_days"], meta["attack_rate"], meta["seed"],
                             a.start_day, a.hours, a.warmup_hours)
    print(f"replaying {len(stream):,} events (generator {a.family}) to {a.url}")
    print("sent", replay(stream, a.url, events_per_sec=a.rate, api_key=a.api_key))
