"""
Phase 2d — live feed receiver.

Run this on the SAME machine as the dashboard (streamlit run
dashboard_app.py), in a separate terminal:

    python live_feed_server.py

It listens on the network (0.0.0.0:8765 by default) for incoming attack
events POSTed as JSON and appends them to data/processed/live_feed.jsonl.
The dashboard's Live Monitor page polls this file for new entries.

Deliberately built with only Python's standard library (http.server) —
no extra dependencies (Flask etc.) needed, so there's nothing new to
install on top of what the project already requires.

TO SEND ATTACKS FROM ANOTHER PHYSICAL MACHINE:
  1. Both machines must be on the same network (same WiFi/LAN).
  2. Find this machine's local IP (Windows: `ipconfig`, look for
     IPv4 Address, e.g. 192.168.1.42).
  3. On the OTHER machine, run attack_injector.py pointed at that IP:
         python attack_injector.py --target 192.168.1.42 --port 8765 ...
  4. If nothing arrives, check this machine's firewall isn't blocking
     the port — Windows will usually prompt to allow it the first time
     this script runs.
"""
import json
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PORT = 8765
LIVE_FEED_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "live_feed.jsonl"

_write_lock = threading.Lock()


class IngestHandler(BaseHTTPRequestHandler):
    def _cors_headers(self):
        # Needed so a browser page (e.g. the phone remote control page,
        # opened from a file:// URL or a different origin) is allowed to
        # POST here at all — without these, the browser blocks the
        # request before it ever reaches this server, silently.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        # Browsers send this "preflight" request automatically before a
        # cross-origin POST with a JSON body — must answer it correctly
        # or the browser never sends the actual POST.
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def do_POST(self):
        if self.path != "/ingest":
            self.send_response(404)
            self._cors_headers()
            self.end_headers()
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            event = json.loads(body)
        except (ValueError, json.JSONDecodeError) as e:
            self.send_response(400)
            self._cors_headers()
            self.end_headers()
            self.wfile.write(f"Invalid request: {e}".encode())
            return

        event["_received_at"] = datetime.now(timezone.utc).isoformat()
        event["_source_addr"] = self.client_address[0]

        LIVE_FEED_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock:
            with open(LIVE_FEED_FILE, "a") as f:
                f.write(json.dumps(event) + "\n")

        print(f"[received from {self.client_address[0]}] {event.get('event_category', 'unknown')}: "
              f"{event.get('true_label', '?')}")

        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "ok"}).encode())

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self._cors_headers()
            self.end_headers()
            self.wfile.write(b"OK")
        elif self.path == "/remote":
            # Serve the phone remote-control page directly from this
            # machine, so a phone only needs to open
            # http://<this-machine-ip>:8765/remote — no file transfer,
            # and no cross-origin issues since the page and the /ingest
            # endpoint share the same origin.
            page = Path(__file__).resolve().parent / "remote_control.html"
            if page.exists():
                body = page.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"remote_control.html not found - run generate_remote_control.py first.")
        elif self.path == "/console":
            # Mock cloud console (generate_console.py) — a page you operate
            # by hand; every action POSTs one cloud_log event to /ingest.
            page = Path(__file__).resolve().parent / "console.html"
            if page.exists():
                body = page.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"console.html not found - run generate_console.py first.")
        else:
            self.send_response(404)
            self._cors_headers()
            self.end_headers()

    def log_message(self, format, *args):
        pass  # suppress default per-request logging; we print our own above


def run(port: int = PORT):
    server = HTTPServer(("0.0.0.0", port), IngestHandler)
    print(f"Live feed server listening on 0.0.0.0:{port}")
    print(f"Writing incoming events to {LIVE_FEED_FILE}")
    print(f"Other machines on this network can send events to: http://<this-machine-ip>:{port}/ingest")
    print("Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
        server.shutdown()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    run(port)
