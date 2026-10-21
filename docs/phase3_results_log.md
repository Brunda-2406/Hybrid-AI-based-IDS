# Phase 3 Results Log (Improvements Phase)

Internal notes. Not final report language (see `phase3_writeup.md`).
Covers: the mock cloud console, how its events map to the detector's
features, bugs and wrong predictions found while building it, what was
and wasn't verified, the validation results, and open items.

## 1. What was built

- `src/generate_console.py` — builds `src/console.html`, a mock cloud
  console operated by hand: sign-in form, storage download, IAM admin
  panel, Launch VM button, plus controls for source region, simulated
  hour and the scenario being performed. Same pattern as
  `generate_remote_control.py`.
- `src/live_feed_server.py` — one added route: `GET /console` serves
  `console.html` (404 with a hint if it hasn't been generated). Nothing
  else in the receiver changed; `/remote` still works.
- `src/validate_console_scenarios.py` — replays console-style events
  through `dashboard_data.score_live_log_event` (the Live Monitor's own
  scoring path) and writes `reports/console_scenario_validation.csv`.
- Unchanged: the receiver's `/ingest`, the Live Monitor's scoring, the
  detector, the risk scoring. The console only produces events.

## 2. Architecture decisions

- **The console sends the same payload the injector and phone remote
  send:** `{"event_category": "cloud_log", "true_label": ..., "event":
  {...}}`, with the event row in the exact column order of
  `LOG_SCHEMA_COLUMNS`. This is why no receiver or scoring change was
  needed.
- **One event per action.** The detector scores single events (its
  features are event type, source region, outcome, role,
  `bytes_ratio_to_baseline`, `instances_ratio_to_baseline`,
  `hour_deviation`, `is_foreign_region`; nothing counts events over a
  window). So "launch 25 VMs" is ONE `vm_create` event with
  `instance_count = 25`, which is what `instances_ratio_to_baseline`
  measures.
- **Demo users come from the simulator's own population.** The console
  calls `generate_user_population` with the same seed and size as the
  log generator and embeds the first user of each role (5 users) with
  their profile. Baselines are looked up by `user_id`, so a made-up ID
  would have no baseline.
- **Region and simulated-hour controls are part of the console.**
  Credential compromise reaches the detector through outcome, region and
  hour, so a demo without those controls would send events that look
  normal.
- **Download sizes are relative to the user's typical volume:** small
  about 1x, medium 2x, huge 15-40x (the same range the injector's
  exfiltration rows use). Large downloads get 20-80 objects, others 1-5.
- **Ground truth is a scenario dropdown.** An event is labeled as an
  attack only if its type belongs to the chosen scenario (login for
  credential compromise, file access for exfiltration, admin action for
  privilege escalation, VM creation for resource abuse). The label feeds
  the dashboard's "True label" column and the validation; the detector
  never reads it.
- **Console login is a mock.** One shared demo password
  (`cloud123`), checked in the page. It exists only to produce
  success/failure outcomes.
- **Validation mirrors the console's recipes in Python** instead of
  driving a browser. This keeps it runnable from the command line but
  duplicates the recipe constants (see limitations).

## 3. Bugs and wrong predictions found

1. **Wrong prediction: wrong passwords would not flag.** I expected a
   failed login from the home region at a normal hour to be missed,
   because there is no failed-login-count feature. Validation showed it
   flagged 100% (error 0.171 on the user's model). Failed logins never
   occur in the normal training data, so `outcome_failure` alone is
   enough. One typo scores like six wrong passwords.
2. **Plan error: one event per VM.** The first plan sent one event per
   launched VM. With a single-event detector this would not produce a
   resource-abuse signal. Changed to one event carrying the count.
3. **Labeling bug in the first console.** An "I am the attacker"
   checkbox labeled every event in the session, including the ordinary
   sign-in before a download, as an attack. Found with a stub-DOM
   smoke test of the page's JavaScript. Replaced with the scenario
   dropdown described above.
4. **Missing initial selection.** The user dropdown relied on the
   browser auto-selecting the first option; set explicitly (also found
   by the smoke test).
5. **Download size boundary.** The first "medium" option was 5x usual,
   which the detector flagged. Changed to 2x. On the user's trained
   model 2x is still flagged (section 5), so the boundary sits between
   1x and 2x there.
6. **A build-environment finding that did not carry over.** The user's
   saved model files were not in the uploaded zip, so I retrained the
   autoencoder in the build environment with 2 seeds (the real run uses
   5). On that model a normal 1-VM launch by the admin was flagged
   every time. On the user's model it is not flagged (0 of 50). That
   result belonged to my retrain and is not a finding about the real
   model. Conversely, the admin-panel-by-admin and 2x-download false
   alarms appeared only on the user's model.

## 4. Verification, and its limits

Done in the build environment:

- Page JavaScript: syntax check, then a smoke test with a stub DOM that
  ran the four presets (credential compromise, exfiltration, privilege
  escalation, resource abuse) and inspected every payload (columns,
  labels, region, hour, count).
- End to end through the real server: `GET /console` returned the page,
  `/remote` still worked, five console-style payloads (with `null` for
  unused fields, as a browser sends them) were POSTed and returned 200,
  were read back with the dashboard's own reader and were scored by the
  dashboard's own scoring function. All four attack events were
  flagged; the normal login was not.
- `validate_console_scenarios.py` ran against the retrained model
  (20 trials per scenario). These numbers are NOT project results and
  shouldn't be quoted.

Done by the user, on the real trained model:

- Ran the console against the live dashboard; reported it worked
  properly and that detection was correct.
- Ran `validate_console_scenarios.py --trials 50`; the CSV is
  `reports/console_scenario_validation.csv` (section 5).

NOT verified by me: which device and network the user ran the console
from (a second device on the same network was not confirmed), and the
page's appearance in a real browser. I did not see the live dashboard
during the user's run.

## 5. Observations from real runs

Validation on the user's trained model, 50 trials per recipe. "Flagged"
is the detector's flag; risk is the Phase 2c score.

| Scenario | Intended as attack | n | Flagged | Mean risk |
|---|---|---|---|---|
| Failed login, foreign region, 03:00 | yes | 50 | 100% | 57.7 |
| Successful login after it | yes | 50 | 100% | 48.3 |
| Huge download (15-40x) | yes | 50 | 100% | 95.0 |
| Non-privileged user opens admin panel | yes | 150 | 100% | 90.0 |
| 25 VMs as one event | yes | 50 | 100% | 55.0 |
| Probe: failed login, home region, daytime | yes | 50 | 100% | 45.6 |
| Probe: download at 5x usual | yes | 50 | 100% | 95.0 |
| Probe: single failed login, foreign, 03:00 | yes | 50 | 100% | 57.7 |
| Normal login | no | 250 | 0% | 0.0 |
| Normal small download | no | 200 | 0% | 0.0 |
| Normal 1-VM launch by admin | no | 50 | 0% | 0.0 |
| **Admin panel opened by an admin** | no | 50 | **100%** | 61.7 |
| **Probe: download at 2x usual** | no | 50 | **100%** | 51.9 |
| Probe: 1-VM launch by non-admin | no | 50 | 100% | 55.0 |

- All four attack recipes were flagged in every trial.
- Two normal-labeled recipes were also flagged on this model: an admin
  using the admin panel, and a download at 2x. The risk score separates
  them from the attacks (61.7 vs 90.0 for a non-admin on the admin
  panel; 51.9 vs 95.0 for a huge download).
- The non-admin 1-VM launch is flagged by design: VM creation by a
  non-admin never occurs in the simulator's normal data.
- `n` counts repeated replays of the same recipes with small random
  variation (minutes, sizes), not independent samples.
- The detector threshold is not recorded in the CSV. Credential failure
  at error 0.171 was flagged, 0.126 (the 2x download) was flagged, and
  0.052 was not, so the threshold lies roughly between 0.05 and 0.13 on this
  model (these are per-recipe means). The exact value is an open item.
- Scores in the 45-62 range sit near the High/Critical and
  Medium/High boundaries; borderline flags from Phase 2c apply.

## 6. Known limitations (state plainly)

- The detector scores single events. It cannot tell one mistyped
  password from a brute-force run, and a single failed login flags at
  any region and hour.
- Failed logins never occur in the simulated normal data, which is why
  `outcome_failure` is so strong. In real logs, occasional failures are
  normal, so this detector would alert on them.
- Rare normal actions can false-alarm (admin panel by an admin, larger
  downloads). Which ones do depends on the trained model: the build
  environment's retrain and the user's model false-alarmed on different
  events.
- The scenarios are scripted by the project team. A human drives them,
  but the operator knows what each recipe does and the recipes follow
  the same four patterns the simulator and detector were built around.
  This shows the live path and the detector's behavior on hand-driven
  input. It is not an independent adversary test and not a measure of
  generalization.
- The console's downloads and VM launches are mocked; nothing is
  downloaded or launched.
- The console password is checked in the page and visible in its source.
  It is not authentication. `/ingest` still has no authentication or
  TLS and binds all interfaces (lab network only, as in Phase 2d).
- `hour_deviation` depends on the simulated-hour control, which the
  operator sets.
- The validation script and the page hold separate copies of the recipe
  constants. If one changes, the other must be updated by hand. The
  full page-to-scorer path was checked separately with five events.
- Validation covers one trained model (the saved autoencoder), not the
  five seeds separately.

## 7. Open items

- [ ] Record the detector's global threshold in the report
      (`dd.load_autoencoder()` -> `prep["global_threshold"]`).
- [ ] Decide what to do about the "medium (2x)" download option: on the
      user's model it is flagged. Options: change it to 1.5x, or keep it
      and present it as the boundary.
- [ ] Confirm the device and network used for the console run before the
      report states a second-device test.
- [ ] Screenshots of the Live Monitor during each of the four scenarios.
- [ ] Add `src/console.html` to `.gitignore` (generated, like
      `remote_control.html`).
- [ ] Optional: a failed-login-count feature or a rolling window. This
      needs retraining and a fresh validation, so run it as a separate
      experiment with a before/after comparison, not as a silent change.
- [ ] Update slide deck and Word progress report with Phase 3.

## 8. Other change made during this phase

The dashboard got a visual refresh: `src/ui_theme.py` (CSS, cards,
charts), `src/.streamlit/config.toml` (dark theme) and a restyled
`src/dashboard_app.py`. Scoring and data logic are unchanged. Checked
with Streamlit's `AppTest` (every page, a full Live Monitor run, a cloud
Live Replay run, no exceptions) and a static render of the components.
Not yet confirmed on the user's screen: chart appearance and the pulse
animations. Live Replay was kept as a backup demo path.

## 9. Files and version control

Safe to commit: `generate_console.py`, `validate_console_scenarios.py`,
`live_feed_server.py`, `ui_theme.py`, `dashboard_app.py`,
`.streamlit/config.toml`, and `reports/console_scenario_validation.csv`.
Do not commit the generated `console.html`.
