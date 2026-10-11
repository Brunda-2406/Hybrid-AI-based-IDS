# Phase 2d Results Log

Internal notes. Not final report language (see `phase2d_writeup.md`).
Covers: dashboard architecture, the live-feed path, bugs and gaps found,
what was and wasn't verified, and open items.

## 1. What was built

- `src/dashboard_data.py` — data/scoring layer, no Streamlit dependency
  (testable with plain Python). Model loading, replay scoring for both
  paths, result-CSV loaders, fusion demo, live-feed read/score functions.
- `src/dashboard_app.py` — Streamlit UI, six sections: Live Monitor,
  Live Replay, Overview, Model Performance, Risk Scoring Explainer,
  Fusion Demo.
- `src/live_feed_server.py` — stdlib `http.server` receiver. `POST
  /ingest` appends to `data/processed/live_feed.jsonl` (adds
  `_received_at`, `_source_addr`); `GET /health`; `GET /remote` serves
  the phone page; answers CORS preflight (`OPTIONS`) and sends
  `Access-Control-Allow-*` headers. Default port 8765, binds 0.0.0.0.
- `src/attack_injector.py` — CLI that samples a REAL row from the
  processed datasets and POSTs it. Works against another machine via
  `--target <ip>`.
- `src/generate_remote_control.py` — builds `remote_control.html` with
  real samples baked in (7 network + 4 cloud-log buttons). Address
  auto-fills when served from `/remote`.
- `risk_scoring.py` additions: `RECOMMENDED_ACTIONS`,
  `recommended_action(severity, borderline)`.

## 2. Architecture decisions

- **Score in one batch, then animate** (Live Replay). Scoring the whole
  window in one model call is far faster than re-scoring per frame; the
  animation only reveals already-scored rows.
- **File-based live feed, not a broker/websocket.** No new dependency,
  inspectable afterward. Fine for one machine; not for scale.
- **Injected events are real dataset rows**, so the demo shows patterns
  the models know. Injector only delivers.
- **Blocking poll loop** inside Streamlit for a user-chosen duration.
  Streamlit reruns the script per interaction and can't interrupt a
  running loop, so true streaming/stop-button wasn't attempted.
- **Graceful degradation**: `models_available()` lets each page show a
  message when an artifact is missing.
- **Kept `use_container_width=True`** despite the deprecation warning.
  The replacement (`width='stretch'`) fails on older Streamlit
  versions; a cosmetic warning is the smaller risk.

## 3. Bugs and gaps found

1. `CATEGORY_LABELS[sample.iloc[i][TARGET_COLUMN]]` raised `TypeError`
   (numpy float used as list index). Fixed with `int(...)`.
2. Browser blocked cross-origin POST from the phone page: no preflight
   handling. Added `do_OPTIONS` + CORS headers (tested: preflight returns
   204 with headers, POST 200).
3. Phone page delivered as a file is fragile (iOS often previews instead
   of running). Server now serves it at `/remote`, same origin, address
   auto-filled.
4. Real use (user's screenshots): an older `data_exfiltration` (95.0)
   from a previous test session stayed as "most urgent" over newer
   events. Correct per design (panel covers the whole session) but
   confusing for a demo. Added **Clear session history**: sets read
   position to the CURRENT end of the feed file (not 0, which would
   re-read old events) and wipes display state; nothing deleted.
5. Injector CLI: multi-word class names need quotes (`"Web Attack"`,
   `"Brute Force"`); unquoted input gives an argparse error. Found by
   the user. Not fixed — documented in run steps.

## 4. Verification, and its limits

Done in the build environment against small stand-in datasets with the
real schema (not the real data):

- Every `dashboard_data.py` function exercised against trained models.
- Streamlit `AppTest`: all six pages load with no exceptions; Live
  Replay and Live Monitor buttons clicked and run to completion;
  Clear-session test confirmed counter jumps to end of file, log empties,
  old event ignored.
- Priority-panel logic tested on a 5-event sequence (lower-scoring events
  never displace the top; a higher one does) and via the full UI on a
  3-event sequence.
- Server: preflight 204 + headers, POST 200, incremental reads isolate
  only new events, `/remote` returns the page (11 buttons, auto-fill).

NOT verified by me: behavior on a real phone or across a real Wi-Fi
network. A plain HTTP GET only proves the server starts, not that page
logic ran — hence AppTest. Stand-in-data numbers from these tests are
NOT project results and shouldn't be quoted.

## 5. Observations from real runs (user's screenshots)

- Sent in sequence: PortScan 30.0 (Medium), Botnet 80.0 (Critical),
  Web Attack 60.0 (High). Earlier session events visible in the table:
  data_exfiltration 95.0 (Critical), several Botnet at 79.8–80.0.
- Scores equal severity weight × 100 (30, 60, 80, 95) because the final
  model is ~100% confident on rows it trained on. This is a mechanics
  demo; the confidence floor only shows its effect on lower-confidence
  (unseen) traffic.
- Risk chart tracked the sequence; priority panel held at the highest
  score; borderline column present in the table.
- User confirmed the full flow working. I took that to include the
  second-device path — confirm that matches what was actually tested
  before the report states it.

## 6. Known limitations (state plainly)

- Overview/Live Replay/Live Monitor use a model trained on the full
  dataset → mechanics, not generalization. Validated numbers live only
  on Model Performance.
- `/ingest` has no authentication or TLS; binds all interfaces. Lab
  network only.
- Monitor window ends after the chosen duration; restart needed.
- Priority panel = highest score this session; there is no
  acknowledge/resolve. (A code comment says "unaddressed" — the
  implementation doesn't track that.)
- No live cross-source fusion; Phase 2c escalation remains a worked
  example (no shared entity key between datasets).
- Flagged cloud events whose event type has no mapping (e.g. `api_call`)
  score 0.0 / Low, so an anomaly flagged there isn't surfaced.
- Network replay is shuffled (Timestamp dropped in Phase 1).
- Phone path requires same network; some campus Wi-Fi isolates clients
  (hotspot is the fallback); Windows Firewall may need to allow Python.

## 7. Open items

- [ ] **Fix the Overview page caption.** It shows "Accuracy in this
      sample" computed with the full-data model on rows it trained on;
      that reads like real accuracy. Reword to a mechanics check and
      point to Model Performance.
- [ ] Add `data/processed/live_feed.jsonl` and `src/remote_control.html`
      to `.gitignore` (generated runtime files).
- [ ] Add `tensorflow` and `streamlit` to `requirements.txt`.
- [ ] Optional: acknowledge/resolve control for the priority panel.
- [ ] Optional: accept quoted/underscored class aliases in the injector.
- [ ] Update slide deck and Word progress report (still stop at 2b).
- [ ] Demo rehearsal checklist with hotspot fallback.

## 8. Files and version control

Code is safe to commit: `dashboard_data.py`, `dashboard_app.py`,
`live_feed_server.py`, `attack_injector.py`,
`generate_remote_control.py`, `risk_scoring.py`. Do not commit the
generated `live_feed.jsonl` or `remote_control.html`; models stay
git-ignored as before.
