"""
Phase 4 / Improvement 4 — the real-time security analytics platform.

    Cloud Event Simulator (event_simulator.py)
            │  POST /events
            ▼
    Event Queue / API          (this file: bounded queue, HTTP API)
            ▼
    Feature Engineering ─► Anomaly Detector ─► Risk Engine     (rt_scorer.py)
            ▼
    Alert Store (SQLite)       (rt_alert_store.py)
            ▼
    Analyst console            GET /           (this file: single-page UI)
            ▼
    Analyst Action             POST /alerts/<id>/action

Endpoints
    GET  /                       analyst console (HTML)
    GET  /health
    GET  /metrics                queue depth, throughput, latency, alert stats
    POST /events                 one event, a list, {"events":[...]}, or the legacy
                                 live-feed wrapper {"event_category":"cloud_log","event":{...}}
    GET  /alerts?status=&min_severity=&limit=
    GET  /alerts/<id>            full evidence + audit trail
    POST /alerts/<id>/action     {"action": acknowledge|escalate|dismiss|contain|reopen,
                                  "analyst": "...", "note": "..."}

Security defaults: binds to 127.0.0.1 only; an optional shared secret
(--api-key / IDS_API_KEY) is required in the X-API-Key header for everything
except "/" and "/health"; bodies are capped at 2 MB and batches at 1000
events; the console renders all event data with textContent (no HTML
injection). This is a project-grade API, not a hardened service: no TLS,
no per-user auth, a single shared secret.

Run:  python realtime_platform.py [--port 8780] [--db data/processed/alerts.db]
"""
import argparse
import hmac
import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import joblib

from config import MODELS_DIR, PROCESSED_DATA_DIR
from rt_alert_store import ACTIONS, AlertStore
from rt_scorer import ScoringPipeline, normalise_event

MAX_BODY = 2 * 1024 * 1024
MAX_BATCH = 1000


class Platform:
    def __init__(self, bundle, db_path=":memory:", queue_size=20000, api_key=None):
        self.store = AlertStore(db_path)
        self.pipeline = ScoringPipeline(bundle, self.store)
        self.queue = queue.Queue(maxsize=queue_size)
        self.api_key = api_key
        self.rejected = self.dropped = self.errors = self.ignored = 0
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True, name="scoring-worker")
        self.started = time.time()

    def start(self):
        self._worker.start()
        return self

    def stop(self):
        self._stop.set()
        self._worker.join(timeout=5)

    def enqueue(self, raw) -> str:
        """Returns 'queued' | 'ignored' | raises ValueError | queue.Full."""
        truth = None
        if isinstance(raw, dict) and "event" in raw and "event_category" in raw:   # legacy live-feed wrapper
            if raw.get("event_category") != "cloud_log":
                self.ignored += 1
                return "ignored"
            truth = raw.get("true_label")
            raw = raw["event"]
        if isinstance(raw, dict) and "_truth" in raw:
            truth = raw.get("_truth")
        ev = normalise_event(raw)          # validate before queueing so bad input gets a 400
        self.queue.put_nowait((ev, str(truth) if truth is not None else None))
        return "queued"

    def _run(self):
        while not self._stop.is_set():
            try:
                ev, truth = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.pipeline.process(ev, truth=truth)
            except Exception:                  # never let one bad event kill the worker
                self.errors += 1
            finally:
                self.queue.task_done()

    def drain(self, timeout=60.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.queue.unfinished_tasks == 0:
                return True
            time.sleep(0.05)
        return False

    def metrics(self) -> dict:
        m = self.pipeline.metrics()
        return {**m, "queue_depth": self.queue.qsize(), "uptime_s": round(time.time() - self.started, 1),
                "rejected_invalid": self.rejected, "dropped_queue_full": self.dropped, "worker_errors": self.errors,
                "ignored_non_cloud": self.ignored, **self.store.stats()}


ANALYST_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Cloud IDS — Analyst Console</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--card:#f6f6f6}
@media (prefers-color-scheme: dark){:root{--bg:#161616;--fg:#eee;--mut:#9a9a9a;--line:#333;--card:#222}}
body{font:14px system-ui,sans-serif;margin:0;padding:16px;background:var(--bg);color:var(--fg)}
h1{font-size:18px;margin:0 0 8px} .m{color:var(--mut)} .bar{display:flex;gap:12px;flex-wrap:wrap;margin:8px 0 12px}
.k{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 10px}
table{width:100%;border-collapse:collapse} th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
.sev{padding:1px 7px;border-radius:10px;color:#fff;font-size:12px}.Critical{background:#b3261e}.High{background:#d9730d}.Medium{background:#a68a00}.Low{background:#587a3a}
button,select,input{font:inherit;padding:3px 8px;margin:1px;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:4px;cursor:pointer}
.ev{font-size:12px;color:var(--mut);margin-top:3px}
</style></head><body>
<h1>Cloud IDS — Analyst Console</h1>
<div class="bar" id="kpis"></div>
<div class="bar">
 <label>Status <select id="fs"><option value="open">open</option><option value="">all</option><option>acknowledged</option><option>escalated</option><option>dismissed</option><option>contained</option></select></label>
 <label>Min severity <select id="fv"><option value="">any</option><option>Medium</option><option>High</option><option>Critical</option></select></label>
 <label>Analyst <input id="an" value="analyst1" size="10"></label>
 <label>API key <input id="key" type="password" size="10" placeholder="if set"></label>
 <span class="m" id="st"></span>
</div>
<table><thead><tr><th>#</th><th>Severity</th><th>Risk</th><th>User</th><th>Type</th><th>Events</th><th>Last event</th><th>Why flagged</th><th>Status / action</th></tr></thead><tbody id="rows"></tbody></table>
<script>
const $=id=>document.getElementById(id);
const hdr=()=>{const h={'Content-Type':'application/json'};const k=$('key').value;if(k)h['X-API-Key']=k;return h};
function el(t,txt,cls){const e=document.createElement(t);if(txt!==undefined)e.textContent=txt;if(cls)e.className=cls;return e}
async function act(id,action){
  const note=action==='dismiss'||action==='contain'?(prompt('Note (optional)')||''):'';
  const r=await fetch('/alerts/'+id+'/action',{method:'POST',headers:hdr(),body:JSON.stringify({action,analyst:$('an').value,note})});
  if(!r.ok)alert('Action failed: '+r.status);load();
}
async function load(){
  try{
    const q=new URLSearchParams({limit:'100'});if($('fs').value)q.set('status',$('fs').value);if($('fv').value)q.set('min_severity',$('fv').value);
    const [a,m]=await Promise.all([fetch('/alerts?'+q,{headers:hdr()}),fetch('/metrics',{headers:hdr()})]);
    if(!a.ok){$('st').textContent='HTTP '+a.status+(a.status===401?' — enter API key':'');return}
    const alerts=(await a.json()).alerts,met=await m.json();
    const kp=$('kpis');kp.replaceChildren();
    [['processed',met.events_processed],['flagged',met.events_flagged],['queue',met.queue_depth],['latency ms',met.mean_latency_ms],['analyst precision',met.analyst_confirmed_precision===null?'n/a':met.analyst_confirmed_precision]]
      .forEach(([k,v])=>{const d=el('div',null,'k');d.append(el('span',k+': ','m'),el('b',String(v)));kp.append(d)});
    const tb=$('rows');tb.replaceChildren();
    alerts.forEach(x=>{
      const tr=el('tr');
      tr.append(el('td',x.id),(()=>{const td=el('td');td.append(el('span',x.severity,'sev '+x.severity));return td})(),el('td',x.risk_score),el('td',x.user_id),
        el('td',x.types_seen.join(', ')),el('td',x.event_count),el('td',x.last_event_ts.replace('T',' ')));
      const why=el('td');(x.evidence[0]?x.evidence[0].top_features:[]).forEach(f=>why.append(el('div',f.feature+' = '+f.value+' ('+Math.round(f.share*100)+'%)','ev')));tr.append(why);
      const ac=el('td');ac.append(el('div',x.status+(x.reopened?' (re-opened '+x.reopened+'x)':''),'m'));
      ['acknowledge','escalate','dismiss','contain'].forEach(a=>{const b=el('button',a);b.onclick=()=>act(x.id,a);ac.append(b)});tr.append(ac);tb.append(tr)});
    $('st').textContent='updated '+new Date().toLocaleTimeString();
  }catch(e){$('st').textContent='error: '+e}
}
$('fs').onchange=$('fv').onchange=load;load();setInterval(load,2500);
</script></body></html>"""


def make_handler(platform: Platform):
    class Handler(BaseHTTPRequestHandler):
        server_version = "CloudIDS/4.0"

        def log_message(self, *a):  # quiet
            pass

        # -- helpers
        def _send(self, code, payload, ctype="application/json"):
            body = payload.encode() if isinstance(payload, str) else json.dumps(payload, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if "text" in ctype else ""))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self) -> bool:
            if not platform.api_key:
                return True
            return hmac.compare_digest(self.headers.get("X-API-Key", ""), platform.api_key)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("body too large")
            return json.loads(self.rfile.read(n) or b"null")

        # -- routes
        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self._send(200, ANALYST_HTML, "text/html")
            if u.path == "/health":
                return self._send(200, {"status": "ok"})
            if not self._authorised():
                return self._send(401, {"error": "invalid or missing X-API-Key"})
            if u.path == "/metrics":
                return self._send(200, platform.metrics())
            if u.path == "/alerts":
                q = parse_qs(u.query)
                try:
                    limit = int(q.get("limit", ["100"])[0])
                except ValueError:
                    return self._send(400, {"error": "limit must be an integer"})
                alerts = platform.store.list_alerts(q.get("status", [None])[0] or None,
                                                    q.get("min_severity", [None])[0] or None, limit)
                return self._send(200, {"alerts": alerts, "count": len(alerts)})
            if u.path.startswith("/alerts/"):
                try:
                    a = platform.store.get_alert(int(u.path.split("/")[2]))
                except (ValueError, IndexError):
                    return self._send(400, {"error": "bad alert id"})
                return self._send(200 if a else 404, a or {"error": "not found"})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorised():
                return self._send(401, {"error": "invalid or missing X-API-Key"})
            u = urlparse(self.path)
            try:
                body = self._body()
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"bad request body: {e}"})

            if u.path == "/events":
                events = body.get("events") if isinstance(body, dict) and "events" in body else body
                events = events if isinstance(events, list) else [events]
                if len(events) > MAX_BATCH:
                    return self._send(413, {"error": f"max {MAX_BATCH} events per request"})
                accepted = invalid = ignored = 0
                errors = []
                for raw in events:
                    try:
                        if platform.enqueue(raw) == "ignored":
                            ignored += 1
                        else:
                            accepted += 1
                    except ValueError as e:
                        invalid += 1
                        platform.rejected += 1
                        if len(errors) < 5:
                            errors.append(str(e))
                    except queue.Full:
                        platform.dropped += 1
                        return self._send(429, {"error": "queue full", "accepted": accepted})
                code = 202 if accepted or ignored else 400
                return self._send(code, {"accepted": accepted, "invalid": invalid, "ignored": ignored, "errors": errors})

            if u.path.startswith("/alerts/") and u.path.endswith("/action"):
                try:
                    alert_id = int(u.path.split("/")[2])
                except (ValueError, IndexError):
                    return self._send(400, {"error": "bad alert id"})
                if not isinstance(body, dict) or body.get("action") not in ACTIONS:
                    return self._send(400, {"error": f"action must be one of {sorted(ACTIONS)}"})
                try:
                    a = platform.store.apply_action(alert_id, body["action"], body.get("analyst", "analyst"), body.get("note", ""))
                except KeyError:
                    return self._send(404, {"error": "not found"})
                return self._send(200, a)
            self._send(404, {"error": "not found"})

    return Handler


def serve(platform: Platform, host="127.0.0.1", port=8780):
    srv = ThreadingHTTPServer((host, port), make_handler(platform))
    srv.daemon_threads = True
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--model", default=str(MODELS_DIR / "cloud_log_temporal_detector.joblib"))
    ap.add_argument("--db", default=str(PROCESSED_DATA_DIR / "alerts.db"))
    ap.add_argument("--api-key", default=os.environ.get("IDS_API_KEY"))
    a = ap.parse_args()
    plat = Platform(joblib.load(a.model), a.db, api_key=a.api_key).start()
    srv = serve(plat, a.host, a.port)
    print(f"platform on http://{a.host}:{a.port}  (api key {'required' if a.api_key else 'NOT set'}; db={a.db})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        plat.stop()
