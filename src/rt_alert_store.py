"""
Phase 4 / Improvement 4 — Alert Store (and the "Analyst Action" step).

One ALERT per incident, not per event: flagged events for the same user
that arrive within `merge_gap` (event time) of the previous one are merged
into the existing alert, which keeps analysts from drowning in the 25-45
alerts a single exfiltration burst would otherwise create. All SQL is
parameterised; event fields are attacker-influenced and are only ever
stored as data.

Alert lifecycle:  open -> acknowledged | escalated | dismissed | contained
                  (any closed state can be re-opened by an analyst; an
                  acknowledged/escalated alert that receives new activity
                  with a HIGHER severity is automatically re-opened)

Every analyst action is written to an audit table.
"""
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

SEVERITY_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
OPEN_STATES = ("open", "acknowledged", "escalated")
ACTIONS = {  # action -> resulting status
    "acknowledge": "acknowledged",
    "escalate": "escalated",
    "dismiss": "dismissed",      # analyst judged it a false positive
    "contain": "contained",      # analyst took response action (e.g. disabled the account)
    "reopen": "open",
}
MAX_EVIDENCE = 25

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    detected_type TEXT NOT NULL,
    types_seen TEXT NOT NULL,
    first_event_ts TEXT NOT NULL,
    last_event_ts TEXT NOT NULL,
    event_count INTEGER NOT NULL,
    max_event_risk REAL NOT NULL,
    risk_score REAL NOT NULL,
    severity TEXT NOT NULL,
    borderline INTEGER NOT NULL,
    recommended_action TEXT NOT NULL,
    evidence TEXT NOT NULL,
    simulator_truth TEXT NOT NULL DEFAULT '[]',
    reopened INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_user ON alerts(user_id, last_event_ts);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status, risk_score);
CREATE TABLE IF NOT EXISTS alert_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id INTEGER NOT NULL REFERENCES alerts(id),
    action TEXT NOT NULL,
    analyst TEXT NOT NULL,
    note TEXT NOT NULL,
    at TEXT NOT NULL
);
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


class AlertStore:
    def __init__(self, path=":memory:", merge_gap_minutes=30):
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.merge_gap = timedelta(minutes=merge_gap_minutes)
        with self._lock:
            self._db.executescript(SCHEMA)

    # ---- writes (called by the scoring worker) -------------------------
    def record_flagged_event(self, *, user_id, event_ts, event_risk: dict, error, threshold, top_features,
                             raw_event: dict, incident_risk_fn, truth=None) -> int:
        """Create or extend the open alert for this user. `incident_risk_fn(
        max_event_risk, n_events, types) -> dict(risk_score, severity,
        borderline, recommended_action)` is supplied by the risk engine."""
        ev = {"ts": event_ts, "event_type": raw_event.get("event_type"), "source_region": raw_event.get("source_region"),
              "outcome": raw_event.get("outcome"), "error": round(float(error), 3),
              "ratio_to_threshold": round(float(error) / threshold, 2) if threshold else None,
              "detected_type": event_risk["detected_type"], "event_risk": event_risk["risk_score"],
              "top_features": top_features}
        with self._lock:
            row = self._find_mergeable(user_id, event_ts)
            if row is None:
                types = [event_risk["detected_type"]]
                r = incident_risk_fn(event_risk["risk_score"], 1, types)
                cur = self._db.execute(
                    "INSERT INTO alerts (user_id,status,detected_type,types_seen,first_event_ts,last_event_ts,event_count,"
                    "max_event_risk,risk_score,severity,borderline,recommended_action,evidence,simulator_truth,updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (user_id, "open", event_risk["detected_type"], json.dumps(types), event_ts, event_ts, 1,
                     event_risk["risk_score"], r["risk_score"], r["severity"], int(r["borderline"]),
                     r["recommended_action"], json.dumps([ev]), json.dumps([truth] if truth else []), _now()))
                self._db.commit()
                return cur.lastrowid

            types = json.loads(row["types_seen"])
            if event_risk["detected_type"] not in types:
                types.append(event_risk["detected_type"])
            n = row["event_count"] + 1
            max_risk = max(row["max_event_risk"], event_risk["risk_score"])
            detected = event_risk["detected_type"] if event_risk["risk_score"] >= row["max_event_risk"] else row["detected_type"]
            r = incident_risk_fn(max_risk, n, types)
            evidence = json.loads(row["evidence"])
            if len(evidence) < MAX_EVIDENCE:
                evidence.append(ev)
            else:  # evidence is capped: keep the first events, and always keep the newest one
                evidence[-1] = ev
            truths = json.loads(row["simulator_truth"])
            if truth and truth not in truths:
                truths.append(truth)
            status, reopened = row["status"], row["reopened"]
            if SEVERITY_RANK[r["severity"]] > SEVERITY_RANK[row["severity"]] and status != "open":
                status, reopened = "open", reopened + 1
            self._db.execute(
                "UPDATE alerts SET status=?,detected_type=?,types_seen=?,first_event_ts=?,last_event_ts=?,event_count=?,max_event_risk=?,"
                "risk_score=?,severity=?,borderline=?,recommended_action=?,evidence=?,simulator_truth=?,reopened=?,updated_at=? WHERE id=?",
                (status, detected, json.dumps(types), min(event_ts, row["first_event_ts"]), max(event_ts, row["last_event_ts"]), n, max_risk, r["risk_score"],
                 r["severity"], int(r["borderline"]), r["recommended_action"], json.dumps(evidence),
                 json.dumps(truths), reopened, _now(), row["id"]))
            self._db.commit()
            return row["id"]

    def _find_mergeable(self, user_id, event_ts):
        """The user's open alert whose [first, last] event-time span is nearest
        to this event, provided it is within `merge_gap` (handles slightly
        out-of-order events)."""
        try:
            t = _parse(event_ts)
        except ValueError:
            return None
        best, best_d = None, None
        for row in self._db.execute("SELECT * FROM alerts WHERE user_id=? AND status IN (?,?,?)", (user_id, *OPEN_STATES)):
            first, last = _parse(row["first_event_ts"]), _parse(row["last_event_ts"])
            d = (first - t) if t < first else (t - last) if t > last else timedelta(0)
            if d <= self.merge_gap and (best_d is None or d < best_d):
                best, best_d = row, d
        return best

    # ---- analyst actions ----------------------------------------------
    def apply_action(self, alert_id: int, action: str, analyst: str = "analyst", note: str = "") -> dict:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}; allowed: {sorted(ACTIONS)}")
        analyst, note = str(analyst)[:64], str(note)[:500]
        with self._lock:
            row = self._db.execute("SELECT id FROM alerts WHERE id=?", (alert_id,)).fetchone()
            if row is None:
                raise KeyError(alert_id)
            self._db.execute("UPDATE alerts SET status=?, updated_at=? WHERE id=?", (ACTIONS[action], _now(), alert_id))
            self._db.execute("INSERT INTO alert_actions (alert_id,action,analyst,note,at) VALUES (?,?,?,?,?)",
                             (alert_id, action, analyst, note, _now()))
            self._db.commit()
        return self.get_alert(alert_id)

    # ---- reads ---------------------------------------------------------
    @staticmethod
    def _to_dict(row, detail=False) -> dict:
        d = dict(row)
        d["types_seen"] = json.loads(d["types_seen"])
        d["simulator_truth"] = json.loads(d["simulator_truth"])
        d["borderline"] = bool(d["borderline"])
        ev = json.loads(d.pop("evidence"))
        d["evidence"] = ev if detail else ev[:3]
        return d

    def get_alert(self, alert_id: int):
        with self._lock:
            row = self._db.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
            if row is None:
                return None
            d = self._to_dict(row, detail=True)
            d["actions"] = [dict(r) for r in self._db.execute(
                "SELECT action,analyst,note,at FROM alert_actions WHERE alert_id=? ORDER BY id", (alert_id,))]
        return d

    def list_alerts(self, status=None, min_severity=None, limit=100) -> list:
        q, args = "SELECT * FROM alerts", []
        where = []
        if status:
            where.append("status=?")
            args.append(status)
        if min_severity:
            ok = [s for s, r in SEVERITY_RANK.items() if r >= SEVERITY_RANK.get(min_severity, 0)]
            where.append(f"severity IN ({','.join('?' * len(ok))})")
            args += ok
        if where:
            q += " WHERE " + " AND ".join(where)
        q += " ORDER BY risk_score DESC, last_event_ts DESC LIMIT ?"
        args.append(max(1, min(int(limit), 500)))
        with self._lock:
            return [self._to_dict(r) for r in self._db.execute(q, args).fetchall()]

    def stats(self) -> dict:
        with self._lock:
            by_status = {r["status"]: r["n"] for r in self._db.execute("SELECT status, COUNT(*) n FROM alerts GROUP BY status")}
            by_sev = {r["severity"]: r["n"] for r in self._db.execute("SELECT severity, COUNT(*) n FROM alerts GROUP BY severity")}
        closed_good = by_status.get("contained", 0) + by_status.get("escalated", 0)
        closed_all = closed_good + by_status.get("dismissed", 0)
        return {"alerts_by_status": by_status, "alerts_by_severity": by_sev,
                "analyst_confirmed_precision": round(closed_good / closed_all, 3) if closed_all else None}
