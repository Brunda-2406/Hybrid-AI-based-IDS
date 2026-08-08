# Phase 2b Results Log

Internal notes. Not final report language (see `phase2b_writeup.md` for
that). Covers: cloud log simulation, autoencoder anomaly detection, and
the threshold investigation.

## 1. What was built

- `src/cloud_log_schema.py` — event types, anomaly types, user profiles,
  MITRE ATT&CK-grounded threat model (4 scenarios)
- `src/generate_cloud_logs.py` — normal + anomalous log generator,
  per-user profile-based deviation (not population outliers)
- `src/cloud_log_features.py` — feature engineering, including
  user-relative deviation features
- `src/train_anomaly_detector.py` — autoencoder trained on normal-only
  data, time-based split, multi-seed evaluation

## 2. Bugs found and fixed during development

1. **numpy/Enum coercion bug**: `rng.choice()` on a list of `EventType`
   Enum members silently stripped the Enum wrapper (since `EventType`
   subclasses `str`), returning bare numpy strings that broke `.value`
   access downstream. Fixed with an index-based `_choice()` helper that
   never lets numpy touch the Enum objects directly.
2. **Missing `outcome_failure` feature**: the feature encoder initially
   derived its category list from the (normal-only) training data.
   Since `outcome="failure"` only ever appears in anomalous rows, it
   would never be learned as a possible category and would silently
   vanish from the feature space — dropping the clearest signal for
   credential-compromise detection with no error message. Fixed by
   using the schema's fixed, known category space (`OUTCOMES = [...]`)
   instead of inferring categories from a data sample.

## 3. Simulated data

233,871 events, 300 users, 60 days. Anomaly rate: 0.398% (931 events) —
deliberately rare, not artificially balanced.

| Anomaly type | Count |
|---|---|
| Data exfiltration | 435 |
| Resource abuse | 246 |
| Credential compromise | 202 |
| Privilege escalation | 48 |

## 4. Detection results (global threshold, final/authoritative run)

| Scenario | Precision | Recall | F1 |
|---|---|---|---|
| Credential compromise | 0.052 | 0.944 | 0.098 |
| Data exfiltration | 0.165 | 1.000 | 0.283 |
| Privilege escalation | 0.014 | 1.000 | 0.028 |
| Resource abuse | 0.108 | 1.000 | 0.195 |

Pattern: recall consistently strong (three scenarios at perfect 1.000
across all 5 seeds), precision consistently weak — same base-rate
dynamic as Botnet in Phase 2a (rare true positives mean many false
alarms per real catch, even with a well-trained detector).

## 5. Per-event-type threshold investigation — timeline

1. **First single run**: per-event-type thresholds looked like a clean
   win — 3/4 scenarios improved, no apparent cost.
2. **Second single run**: contradicted the first — credential-compromise
   recall nearly halved (0.969 → 0.500). Root cause: `login` events have
   a naturally wider normal reconstruction-error distribution than other
   event types, so using login's own distribution set too permissive a
   bar for login-based attacks specifically.
3. **Selective fix**: excluded `login` from per-event-type thresholding
   (keeps global threshold for login only), based on this evidence —
   same pattern as Phase 2a's Botnet exclusion.
4. **Multi-seed validation (5 seeds) — sandbox run**: per-event-type
   showed small consistent F1 gains for the 3 non-login scenarios, no
   cost to credential-compromise (identical, since login always uses
   global regardless of mode).
5. **Multi-seed validation — authoritative dev machine (3 independent
   runs)**: **contradicted the sandbox result.** Global threshold
   matched or beat per-event-type on every metric, every run, with
   2-5x lower variance across seeds.

**Conclusion**: cross-platform disagreement traced to TensorFlow's
floating-point non-determinism across hardware (documented framework
behavior, not a bug) — with only 30 training epochs, small numeric
differences compound into meaningfully different learned weights.
Given the authoritative machine's results consistently favored the
simpler approach across 3 separate runs, **global threshold is the
deployment default** (`DEPLOY_THRESHOLD_MODE = "global"` in
`train_anomaly_detector.py`). Per-event-type logic is kept in the
codebase, tested, and documented, but not deployed.

## 6. Report framing

This is a genuinely strong methodology story: a plausible-looking
improvement was tested properly (multi-seed, cross-platform) and
correctly rejected when the evidence didn't hold up — the same rigor
that, in Phase 2a, DID validate a similar-looking fix (Botnet exclusion)
when the evidence supported it. The point isn't that every fix works;
it's that the evaluation process is trustworthy either way.

## 7. Open items / handoff to Phase 2c

- [ ] This detector's binary flag / reconstruction error becomes a
      second input signal alongside Phase 2a's flow classifier output
- [ ] Both phases show the same structural pattern (strong recall, weak
      precision on rare classes) — use this as direct justification for
      requiring corroborating signal across both before high-severity
      alerts, not just single-source triggers
- [ ] Consider whether an ensemble of multiple trained autoencoders
      (given credential-compromise's run-to-run instability) is worth
      exploring if time permits — noted as a possible robustness
      improvement, not required for the current scope

## 8. Files and version control note

- `src/cloud_log_schema.py`, `src/generate_cloud_logs.py`,
  `src/cloud_log_features.py`, `src/train_anomaly_detector.py` — code,
  safe to commit
- `reports/cloud_log_anomaly_detection_*.csv` — safe to commit
- `data/processed/cloud_logs_simulated.parquet` — check size before
  committing; likely fine, but confirm against repo size limits
- `models/cloud_log_autoencoder.keras`,
  `models/cloud_log_autoencoder_preprocessing.joblib` — **git-ignored**,
  share directly with the team, not via git
