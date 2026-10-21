"""
Phase 4 — end-to-end demo of the real-time platform:

    simulator -> HTTP API -> queue -> features -> detector -> risk -> alert store -> analyst action

Starts the platform in-process, replays one day of the held-out generator
(B) through the HTTP API, then plays a simple analyst against the alert
API (contain Critical alerts, dismiss alerts whose simulator label says
'normal', acknowledge the rest) and prints how the alerts line up with
what was injected.

Run:  python demo_realtime_pipeline.py [--family B] [--start-day 50] [--hours 24]
(If models/cloud_log_temporal_detector.joblib is missing it trains a small one first.)
"""
import argparse
import json
import tempfile
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

import joblib

from config import MODELS_DIR
from event_simulator import build_stream, replay
from realtime_platform import Platform, serve
from train_temporal_detector import BUNDLE_PATH, train_bundle


def http(method, url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main(family="B", start_day=50, hours=24, port=8780):
    bundle = joblib.load(BUNDLE_PATH) if Path(BUNDLE_PATH).exists() else train_bundle(n_users=150)
    meta = bundle.meta
    stream, _ = build_stream(family, meta["n_users"], meta["n_days"], meta["attack_rate"], meta["seed"], start_day, hours)
    n_inc = stream.loc[stream.is_anomalous, "incident_id"].nunique()
    print(f"stream: {len(stream):,} events incl. 24h warm-up; {n_inc} injected incidents (generator {family})")

    db = Path(tempfile.mkdtemp()) / "alerts.db"
    plat = Platform(bundle, db).start()
    srv = serve(plat, "127.0.0.1", port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    t = time.time()
    replay(stream, base)
    plat.drain(300)
    dt = time.time() - t
    m = http("GET", base + "/metrics")
    print(f"processed {m['events_processed']:,} events in {dt:.1f}s ({m['events_processed'] / dt:.0f} ev/s), "
          f"mean scoring latency {m['mean_latency_ms']} ms, {m['events_flagged']} events flagged")

    alerts = http("GET", base + "/alerts?limit=500")["alerts"]
    print(f"\n{len(alerts)} alerts (one per incident). Top 5 by risk:")
    for a in alerts[:5]:
        tf = a["evidence"][0]["top_features"][0]
        print(f"  #{a['id']:<3} {a['severity']:<8} risk={a['risk_score']:<5} {a['user_id']} {a['types_seen']} "
              f"events={a['event_count']} first-signal={tf['feature']}  truth={a['simulator_truth'][:2]}")

    # --- simulated analyst -------------------------------------------------
    for a in alerts:
        truth_attack = any(t != "normal" for t in a["simulator_truth"])
        if not truth_attack:
            act, note = "dismiss", "no attack indicators in context"
        elif a["severity"] == "Critical":
            act, note = "contain", "account disabled pending review"
        else:
            act, note = "acknowledge", ""
        http("POST", f"{base}/alerts/{a['id']}/action", {"action": act, "analyst": "demo-analyst", "note": note})
    final = http("GET", base + "/metrics")
    print("\nafter analyst actions:", final["alerts_by_status"], "| analyst-confirmed precision:",
          final["analyst_confirmed_precision"])

    # --- how do alerts line up with the injected incidents? -----------------
    attack_alerts = [a for a in alerts if any(t != "normal" for t in a["simulator_truth"])]
    covered = {t.split("/")[0] + "/" + t.split("/")[1] for a in attack_alerts for t in a["simulator_truth"] if t != "normal"}
    print(f"alerts containing at least one injected attack event: {len(attack_alerts)}/{len(alerts)}")
    print("scenario/variants surfaced:", dict(Counter(c.split("/")[0] for c in covered)))
    srv.shutdown()
    plat.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["A", "B"], default="B")
    ap.add_argument("--start-day", type=int, default=50)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--port", type=int, default=8780)
    a = ap.parse_args()
    main(a.family, a.start_day, a.hours, a.port)
