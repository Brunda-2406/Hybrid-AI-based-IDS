# Phase 2c Results Log

Internal notes. Not final report language. Covers: risk-scoring design,
the deployable-model gap found and fixed, the confidence-floor bug found
and fixed during validation, and the honest limits of "validating"
severity weights.

## 1. What was built

- `src/risk_scoring.py` — converts either detector's output (Phase 2a
  classification or Phase 2b anomaly detection) into a 0-100 risk score,
  a severity tier (Low/Medium/High/Critical), and a borderline flag.
- `src/train_final_model.py` — trains and saves ONE final deployable
  multi-class model on the full dataset, using the evidence-based
  Botnet exclusion from Phase 2a.
- `src/demo_risk_pipeline.py` — end-to-end demonstration on real data
  for both detection paths (network flows and cloud logs), plus a
  fusion worked example.
- `src/validate_risk_weights.py` — face-validity check, sensitivity
  analysis, and documentation of the confidence-floor fix.

## 2. A real gap found and fixed: no deployable model existed

`train_multiclass.py` (Phase 2a) only performs k-fold cross-validation —
that validates the methodology and produces trustworthy metrics, but
never saves a single model artifact usable to score new, incoming
flows. `train_final_model.py` fills this gap: trains RF and XGBoost once
on the full dataset (same resampling, Botnet exclusion included) and
saves them. Verified the saved model actually loads and predicts
correctly on new data before treating this as done.

**Important caveat, stated explicitly in the code**: this final model's
own training accuracy is NOT a valid performance estimate (it saw all
its own training data). Reported performance still comes from Phase
2a's k-fold results. This script exists purely to produce something
deployable.

## 3. Risk-scoring design

Two weight tables, one per detection path, both reasoned a priori
(no ground-truth "true severity" label exists to fit against):

**Network (Phase 2a):**

| Category | Weight | Reasoning |
|---|---|---|
| Infiltration | 0.90 | Full host compromise — worst-case outcome |
| Botnet | 0.80 | Compromised + remotely controlled, cascading risk |
| DDoS | 0.70 | Availability impact at scale |
| DoS | 0.65 | Same as DDoS, smaller blast radius |
| Web Attack | 0.60 | App-layer impact, not full host compromise |
| Brute Force | 0.50 | Attempt only — Phase 2a doesn't confirm success |
| PortScan | 0.30 | Reconnaissance — precursor, not damage (MITRE Pre-ATT&CK) |
| BENIGN | 0.00 | No impact |

**Cloud log (Phase 2b):**

| Anomaly type | Weight | Reasoning |
|---|---|---|
| Data exfiltration | 0.95 | Realized damage — confidentiality already lost |
| Privilege escalation | 0.90 | Direct step toward full compromise |
| Credential compromise | 0.70 | Entry point, not the worst outcome itself |
| Resource abuse | 0.55 | Cost/availability impact, no confidentiality loss |

**Architectural note, stated explicitly in code and must be stated the
same way in the report**: Phase 2a's CIC-IDS2017 flows and Phase 2b's
simulated logs are independently generated datasets with no shared
entity key. "Hybrid" means both detectors feed one shared scoring
framework — NOT a row-level join of the two datasets. `fuse_risk()` is
a worked-example function demonstrating the intended escalation logic,
not something applied to a literal joined dataset.

## 4. A real gap in the cloud-log path: no type classification

The autoencoder outputs a reconstruction error, not a labeled anomaly
type — but `score_log_event()` needs a type to pick the right severity
weight. In real deployment, the ground-truth label used for evaluation
wouldn't be available at detection time. Fixed with a heuristic: infer
likely type from `event_type` (login→credential_compromise,
admin_action→privilege_escalation, file_access→data_exfiltration,
vm_create→resource_abuse) — this works because the generator ties each
anomaly type to one event type by construction. Verified against real
trained-model output: all 4 real anomalies had inferred type exactly
matching the true injected type.

## 5. A real bug found during validation: confidence could suppress severe alerts

Testing edge cases (severe type + low confidence) before trusting the
formula surfaced a real problem: `risk = severity_weight × confidence`
let low confidence fully suppress even the most severe attack type.

**Concrete case that exposed it**: Infiltration (weight 0.90) at 40%
confidence scored 36.0 (Medium) — the *same tier* as PortScan (weight
0.30, reconnaissance) at 95% confidence (28.5). An analyst triaging by
tier alone would treat these as equally urgent, which risks burying
alerts for the category that most needs attention — Infiltration
already has the weakest detection reliability of any class (Phase 2a:
0.58-0.64 precision).

**Fix**: `CONFIDENCE_FLOOR = 0.5` — raw confidence is rescaled into
`[0.5, 1.0]` before multiplying by severity weight. Verified this fixes
the specific case (Infiltration at 40% confidence now scores 63.0,
High) while leaving low-severity categories essentially unchanged
(PortScan at 95% confidence: 28.5 → 29.2). Full regression suite
(BENIGN always 0, invalid categories still raise errors, log scoring,
fusion) re-run and passed after the fix.

## 6. Sensitivity analysis — an honest, not-fully-resolved finding

Perturbed all network weights by ±15% across 20 trials, checked how
often the resulting severity tier changed for a battery of realistic
(class, confidence) test cases.

**Result: 18.6% of tier assignments changed** (78/420 comparisons) —
above the 10% stability bar set going in. Root cause: many scores land
within 1-2 points of a tier boundary (e.g. PortScan at 0.7 confidence:
25.5, right against the 25 cutoff).

**Decision**: rather than keep adjusting weights to force better-looking
stability (which risks becoming arbitrary itself), added
`is_borderline()` — flags any score within 3 points of a tier boundary
so a dashboard/analyst applies extra scrutiny instead of trusting a
hard cutoff blindly. Verified it correctly flags all 5 cases the
sensitivity analysis identified as fragile, and correctly does NOT flag
clearly-stable cases (BENIGN, high-confidence Infiltration).

This is reported as a known, mitigated-but-not-eliminated limitation —
not hidden, and not oversold as "solved."

## 7. Demo results (real data, both paths)

**Network path**: 8/8 real flow samples (one per class) correctly
classified and risk-scored. Note: final model trained on the full
dataset, so this demonstrates pipeline mechanics, not generalization —
Phase 2a's k-fold results remain the reported performance numbers.

**Cloud log path**: 4/4 real anomalous events correctly flagged, with
event-type-based type inference matching the true injected type in
every case. The 1 real normal event sampled was correctly NOT flagged
(reconstruction error far below threshold).

**Fusion worked example**: Botnet (network, 68.8, High) + resource_abuse
(cloud log, 46.4, Medium) → fused to 83.8 (Critical) — demonstrates the
escalation logic, not a real joined detection.

## 8. Known limitations (state these plainly in the report)

- Severity weights are reasoned judgments aligned with CVSS/MITRE
  framework categories — defensible, not provable, since no ground-truth
  "true severity" exists to validate against empirically.
- 18.6% tier-boundary sensitivity remains after the confidence-floor
  fix; mitigated via borderline flagging, not eliminated.
- Fusion logic is a worked example. The two datasets have no shared
  entity key — do not imply otherwise in the report or viva.
- Cloud-log anomaly type is inferred from event_type, not directly
  classified — a reasonable heuristic given the generator's design, but
  would need re-validation if the event-type-to-scenario mapping ever
  becomes less clean-cut (e.g. an anomaly type spanning multiple event
  types).

## 9. Handoff to Phase 2d (dashboard)

Every scored event should display: predicted/inferred type, confidence
(raw, not floor-adjusted), risk score, severity tier, and the borderline
flag — borderline cases should get distinct visual treatment (e.g. a
"review recommended" indicator) rather than being shown identically to
confidently-tiered alerts.
