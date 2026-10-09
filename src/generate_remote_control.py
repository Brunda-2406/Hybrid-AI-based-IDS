"""
Phase 2d — generates a single, self-contained HTML page that lets you
send real attacks to the dashboard from a PHONE (or any device with a
browser — no Python install needed on that device).

Run once on the dashboard machine:

    python generate_remote_control.py

This creates remote_control.html in this folder. EASIEST: start
live_feed_server.py and open http://<this-machine-ip>:8765/remote on the
phone — the server hands the page over directly, nothing to transfer.
(Fallback: copy the file to the phone and open it there, then type the
IP in.) Either way, each button sends a real attack sample pulled from
your actual dataset when this script ran, not invented.

Requires live_feed_server.py to be running on this machine, and both
devices to be on the same WiFi/network.
"""
import json
from pathlib import Path

import pandas as pd

from config import CLOUD_LOGS_FILE, PROCESSED_MULTICLASS_FILE

NETWORK_CLASSES = ["Botnet", "DDoS", "DoS", "Infiltration", "PortScan", "Brute Force", "Web Attack"]
CATEGORY_TO_LABEL_IDX = {
    "BENIGN": 0, "Botnet": 1, "Brute Force": 2, "DDoS": 3,
    "DoS": 4, "Infiltration": 5, "PortScan": 6, "Web Attack": 7,
}
LOG_ANOMALY_TYPES = ["data_exfiltration", "privilege_escalation", "credential_compromise", "resource_abuse"]

OUTPUT_FILE = Path(__file__).resolve().parent / "remote_control.html"


def collect_network_samples() -> dict:
    samples = {}
    if not PROCESSED_MULTICLASS_FILE.exists():
        print(f"WARNING: {PROCESSED_MULTICLASS_FILE} not found — skipping network attack buttons.")
        return samples

    df = pd.read_parquet(PROCESSED_MULTICLASS_FILE)
    for cls in NETWORK_CLASSES:
        idx = CATEGORY_TO_LABEL_IDX[cls]
        matches = df[df["Label"] == idx]
        if len(matches) == 0:
            continue
        row = matches.sample(n=1, random_state=hash(cls) % (2**31)).iloc[0]
        features = row.drop("Label").to_dict()
        samples[cls] = {"event_category": "network", "true_label": cls, "features": features}
    return samples


def collect_log_samples() -> dict:
    samples = {}
    if not CLOUD_LOGS_FILE.exists():
        print(f"WARNING: {CLOUD_LOGS_FILE} not found — skipping cloud log attack buttons.")
        return samples

    df = pd.read_parquet(CLOUD_LOGS_FILE)
    for atype in LOG_ANOMALY_TYPES:
        matches = df[df["anomaly_type"] == atype]
        if len(matches) == 0:
            continue
        row = matches.sample(n=1, random_state=hash(atype) % (2**31)).iloc[0]
        event = row.to_dict()
        event["timestamp"] = str(event["timestamp"])
        samples[atype] = {"event_category": "cloud_log", "true_label": atype, "event": event}
    return samples


HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IDS Attack Remote Control</title>
<style>
  body {{ font-family: -apple-system, Roboto, Arial, sans-serif; background:#111; color:#eee; margin:0; padding:16px; }}
  h1 {{ font-size:1.3em; }}
  input {{ width:100%; padding:12px; font-size:1em; border-radius:8px; border:1px solid #444; background:#222; color:#eee; box-sizing:border-box; margin-bottom:16px; }}
  .section {{ margin-bottom: 20px; }}
  .section h2 {{ font-size:1em; color:#999; text-transform:uppercase; letter-spacing:1px; }}
  button {{ display:block; width:100%; padding:16px; margin-bottom:10px; font-size:1.05em; font-weight:bold;
            border:none; border-radius:10px; color:white; }}
  .network-btn {{ background:#2E86AB; }}
  .cloud-btn {{ background:#A23B72; }}
  #status {{ margin-top:16px; padding:12px; border-radius:8px; font-size:0.95em; min-height:20px; }}
  .ok {{ background:#1b4d1b; color:#9f9; }}
  .err {{ background:#4d1b1b; color:#f99; }}
</style>
</head>
<body>
<h1>IDS Attack Remote Control</h1>
<p>Enter the dashboard machine's IP (find it there via <code>ipconfig</code>):</p>
<input id="target" placeholder="e.g. 192.168.1.42:8765" value="192.168.1.42:8765">

<div class="section">
  <h2>Network Attacks (Phase 2a)</h2>
  {network_buttons}
</div>

<div class="section">
  <h2>Cloud Log Attacks (Phase 2b)</h2>
  {cloud_buttons}
</div>

<div id="status"></div>

<script>
const PAYLOADS = {payloads_json};

// When this page is served by live_feed_server.py (http://<ip>:8765/remote),
// fill in the address automatically so there is nothing to type.
if (location.protocol.startsWith('http')) {{
  document.getElementById('target').value = location.host;
}}

async function sendAttack(key) {{
  const target = document.getElementById('target').value.trim();
  const statusEl = document.getElementById('status');
  statusEl.className = '';
  statusEl.textContent = 'Sending ' + key + '...';
  try {{
    const resp = await fetch('http://' + target + '/ingest', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(PAYLOADS[key]),
    }});
    if (resp.ok) {{
      statusEl.className = 'ok';
      statusEl.textContent = 'Sent ' + key + ' successfully! Check the dashboard.';
    }} else {{
      statusEl.className = 'err';
      statusEl.textContent = 'Server responded with an error (' + resp.status + ').';
    }}
  }} catch (e) {{
    statusEl.className = 'err';
    statusEl.textContent = 'Failed to reach ' + target + ' — is live_feed_server.py running? Same WiFi network?';
  }}
}}
</script>
</body>
</html>
"""


def build_buttons(samples: dict, css_class: str) -> str:
    buttons = []
    for key in samples:
        label = key.replace("_", " ").title()
        buttons.append(f'<button class="{css_class}" onclick="sendAttack(\'{key}\')">Send {label} Attack</button>')
    return "\n  ".join(buttons) if buttons else "<p><em>No samples available — run preprocessing first.</em></p>"


def run():
    network_samples = collect_network_samples()
    cloud_samples = collect_log_samples()

    all_payloads = {**network_samples, **cloud_samples}
    if not all_payloads:
        raise RuntimeError("No real samples found — run preprocess_multiclass.py and/or generate_cloud_logs.py first.")

    html = HTML_TEMPLATE.format(
        network_buttons=build_buttons(network_samples, "network-btn"),
        cloud_buttons=build_buttons(cloud_samples, "cloud-btn"),
        payloads_json=json.dumps(all_payloads),
    )

    OUTPUT_FILE.write_text(html)
    print(f"Generated {OUTPUT_FILE}")
    print(f"Contains {len(network_samples)} network attack button(s) and {len(cloud_samples)} cloud log attack button(s).")
    print("\nEasiest: run live_feed_server.py, then open http://<this-machine-ip>:8765/remote on your phone.")
    print("Make sure live_feed_server.py is running and both devices are on the same network.")


if __name__ == "__main__":
    run()
