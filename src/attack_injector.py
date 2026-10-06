"""
Phase 2d — attack injector.

Run this from ANY machine on the same network as the dashboard machine
(a different laptop, phone via Termux, etc.) to simulate sending a real
attack to the dashboard's live feed server.

Sends REAL rows sampled from your actual datasets (not fabricated data),
so what arrives at the dashboard is a genuine attack pattern your models
were trained to recognize — this script's only job is to deliver it over
the network, not to invent one.

Usage examples (run on the SENDING machine):

    # Send one real Botnet network flow to a dashboard at 192.168.1.42
    python attack_injector.py --target 192.168.1.42 --port 8765 \\
        --type network --attack-class Botnet

    # Send 5 real data-exfiltration cloud log events, 2 seconds apart
    python attack_injector.py --target 192.168.1.42 --port 8765 \\
        --type cloud_log --attack-class data_exfiltration --count 5 --delay 2

    # Test locally first (sender and receiver on the same machine)
    python attack_injector.py --target 127.0.0.1 --port 8765 \\
        --type network --attack-class Infiltration

NOTE: this script needs read access to the same processed dataset files
the dashboard uses (data/processed/dataset_multiclass.parquet and/or
cloud_logs_simulated.parquet) to pull a real sample — so it's easiest to
run from a COPY of this project folder on the sending machine, or point
--data-dir at a shared location both machines can read.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

NETWORK_CLASSES = ["BENIGN", "Botnet", "Brute Force", "DDoS", "DoS", "Infiltration", "PortScan", "Web Attack"]
CATEGORY_TO_LABEL_IDX = {name: i for i, name in enumerate(NETWORK_CLASSES)}
LOG_ANOMALY_TYPES = ["data_exfiltration", "privilege_escalation", "credential_compromise", "resource_abuse"]


def load_real_network_sample(data_dir: Path, attack_class: str) -> dict:
    df = pd.read_parquet(data_dir / "dataset_multiclass.parquet")
    target_idx = CATEGORY_TO_LABEL_IDX[attack_class]
    matches = df[df["Label"] == target_idx]
    if len(matches) == 0:
        raise ValueError(f"No real samples found for class {attack_class!r} in the dataset.")
    row = matches.sample(n=1).iloc[0]
    features = row.drop("Label").to_dict()
    return {"event_category": "network", "true_label": attack_class, "features": features}


def load_real_log_sample(data_dir: Path, anomaly_type: str) -> dict:
    df = pd.read_parquet(data_dir / "cloud_logs_simulated.parquet")
    matches = df[df["anomaly_type"] == anomaly_type]
    if len(matches) == 0:
        raise ValueError(f"No real samples found for anomaly type {anomaly_type!r} in the dataset.")
    row = matches.sample(n=1).iloc[0]
    event = row.to_dict()
    event["timestamp"] = str(event["timestamp"])  # make JSON-serializable
    return {"event_category": "cloud_log", "true_label": anomaly_type, "event": event}


def send_event(target: str, port: int, event: dict) -> bool:
    url = f"http://{target}:{port}/ingest"
    data = json.dumps(event).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status == 200
    except Exception as e:
        print(f"  FAILED to send: {e}")
        print(f"  Check: is live_feed_server.py running on {target}? Are both machines on the same network?")
        return False


def main():
    parser = argparse.ArgumentParser(description="Send a real attack sample to the dashboard's live feed.")
    parser.add_argument("--target", required=True, help="IP address of the machine running the dashboard/live_feed_server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--type", choices=["network", "cloud_log"], required=True)
    parser.add_argument("--attack-class", required=True, help="e.g. Botnet, Infiltration, DDoS (network) or data_exfiltration, privilege_escalation, credential_compromise, resource_abuse (cloud_log)")
    parser.add_argument("--count", type=int, default=1, help="Number of events to send")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between events")
    parser.add_argument("--data-dir", default=None, help="Path to data/processed/ (defaults to ../data/processed relative to this script)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).resolve().parent.parent / "data" / "processed"

    if args.type == "network" and args.attack_class not in NETWORK_CLASSES:
        print(f"Unknown network class {args.attack_class!r}. Valid: {NETWORK_CLASSES}")
        sys.exit(1)
    if args.type == "cloud_log" and args.attack_class not in LOG_ANOMALY_TYPES:
        print(f"Unknown anomaly type {args.attack_class!r}. Valid: {LOG_ANOMALY_TYPES}")
        sys.exit(1)

    print(f"Sending {args.count} real '{args.attack_class}' ({args.type}) event(s) to {args.target}:{args.port}...\n")

    for i in range(args.count):
        try:
            if args.type == "network":
                event = load_real_network_sample(data_dir, args.attack_class)
            else:
                event = load_real_log_sample(data_dir, args.attack_class)
        except (FileNotFoundError, ValueError) as e:
            print(f"Error loading sample: {e}")
            sys.exit(1)

        success = send_event(args.target, args.port, event)
        status = "sent" if success else "FAILED"
        print(f"[{i + 1}/{args.count}] {status}: {args.attack_class}")

        if i < args.count - 1:
            time.sleep(args.delay)

    print("\nDone.")


if __name__ == "__main__":
    main()
