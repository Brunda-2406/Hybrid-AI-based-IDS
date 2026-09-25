# Phase 2c: Hybrid Model & Risk Scoring — Results

## Overview

Phases 2a and 2b each produce a detection signal — a network-flow
classification and a cloud-log anomaly flag — but neither alone tells a
security analyst how urgently to respond. Phase 2c addresses this with a
risk-scoring layer: a single framework that converts either detector's
output into a comparable 0-100 risk score and a severity tier
(Low/Medium/High/Critical), so both signals can be prioritized together
on one dashboard.

**Architectural clarification, stated explicitly here and in the code**:
Phase 2a's CIC-IDS2017 flows and Phase 2b's simulated cloud logs are
independently generated datasets with no shared entity key linking a
specific flow to a specific log event. "Hybrid" in this project means
both detectors feed one shared scoring framework — not a row-level join
of the two datasets. The fusion logic demonstrated later in this section
is a worked example of the intended escalation behavior, not something
applied to a literal joined dataset.

## Closing a Gap: A Deployable Model

Phase 2a's `train_multiclass.py` performs stratified k-fold
cross-validation — the right approach for producing trustworthy
performance metrics, but it never saves a single model artifact that
could score a genuinely new incoming flow. This gap was closed by
training one final model on the full dataset (using the same
evidence-based Botnet exclusion validated in Phase 2a) and saving it as
a deployable artifact. Its own training accuracy is not treated as a
performance claim — Phase 2a's cross-validated results remain the
reported metrics; this model exists purely to make Phase 2c and the
Phase 2d dashboard possible.

## Risk-Scoring Design

Severity weights were assigned per category based on established
security risk frameworks (CVSS impact categories, MITRE ATT&CK tactic
severity), documented individually rather than chosen arbitrarily:

| Network category | Weight | Cloud log anomaly | Weight |
|---|---|---|---|
| Infiltration | 0.90 | Data exfiltration | 0.95 |
| Botnet | 0.80 | Privilege escalation | 0.90 |
| DDoS | 0.70 | Credential compromise | 0.70 |
| DoS | 0.65 | Resource abuse | 0.55 |
| Web Attack | 0.60 | | |
| Brute Force | 0.50 | | |
| PortScan | 0.30 | | |
| BENIGN | 0.00 | | |

These weights are reasoned judgments, not values fitted to data — no
ground-truth "true severity" label exists to validate against
empirically. What follows is what genuine validation of a judgment call
looks like: checking it against established frameworks, testing its
robustness, and stress-testing the formula's actual behavior.

## A Real Design Flaw Found During Validation

Testing edge cases before trusting the scoring formula surfaced a
genuine problem. The naive formula (`risk = severity_weight ×
confidence`) let low model confidence fully suppress even the most
severe attack type's score:

**Infiltration detected at only 40% confidence scored 36.0 (Medium) —
the same tier as PortScan (simple reconnaissance) detected at 95%
confidence (28.5).** An analyst triaging by severity tier alone would
treat these as equally urgent, which risks under-prioritizing exactly
the category that most needs attention: Infiltration already has the
weakest detection reliability of any class in this project (Phase 2a:
0.58-0.64 precision).

**Fix**: raw confidence is rescaled into a `[0.5, 1.0]` range before
being multiplied by severity weight, rather than the full `[0, 1]`
range. This keeps severe categories visible across the realistic
confidence spectrum while leaving low-severity categories' scores
essentially unchanged — verified directly: Infiltration at 40%
confidence now scores 63.0 (High), while PortScan at 95% confidence
moved only marginally (28.5 → 29.2).

## Sensitivity Analysis: An Honest, Partially-Resolved Finding

Weights were perturbed by ±15% across 20 trials to test whether the
resulting severity-tier assignments are robust to reasonable uncertainty
in the chosen values. **18.6% of tier assignments changed** — above the
10% stability threshold set going in. The cause: several scores land
within 1-2 points of a tier boundary (e.g. PortScan at 70% confidence
scores 25.5, immediately against the Medium/Low cutoff of 25).

Rather than keep adjusting individual weights to force a better-looking
stability number — which would itself become an arbitrary exercise —
scores within 3 points of a tier boundary are now flagged as
**borderline**, prompting a dashboard or analyst to apply additional
scrutiny rather than trusting a hard cutoff at face value. This
correctly identifies exactly the cases the sensitivity analysis found to
be most fragile. This is reported as a known, mitigated limitation, not
claimed as fully resolved.

## Closing a Second Gap: Anomaly Type Inference

`score_log_event()` requires knowing which anomaly type an event
resembles to apply the correct severity weight — but Phase 2b's
autoencoder outputs only a reconstruction error, not a classified type.
In real deployment, the ground-truth label available during evaluation
would not exist at detection time. This was resolved with a heuristic
grounded in what real deployment does provide: since each anomaly type
is tied to one specific event type by construction (credential
compromise → login events, privilege escalation → admin actions, data
exfiltration → file access, resource abuse → VM creation), the anomaly
type is inferred from the observable event type rather than read from a
label that wouldn't exist in production. Verified against real data:
this inference matched the true injected anomaly type in every tested
case.

## End-to-End Demonstration

Both detection paths were run on real data through the complete
scoring pipeline:

- **Network flow path**: all 8 real samples (one per class) correctly
  classified and risk-scored, with severity escalating sensibly by
  category (BENIGN → Low, Infiltration → Critical).
- **Cloud log path**: all 4 real anomalous events correctly flagged,
  with inferred type matching ground truth in every case; the one real
  normal event sampled was correctly left unflagged.
- **Fusion (worked example)**: a scenario combining Botnet-like network
  traffic with anomalous cloud resource activity — 68.8 (High) and 46.4
  (Medium) individually, escalating to 83.8 (Critical) when treated as
  corroborating evidence.

## Known Limitations

- Severity weights are defensible, framework-aligned judgments — not
  empirically provable, since no ground-truth severity label exists.
- Tier-boundary sensitivity (18.6%) is mitigated via borderline flagging,
  not eliminated.
- Fusion demonstrates intended logic; the two underlying datasets are
  not literally joined and should never be described as such.
- Cloud-log type inference relies on the current one-to-one mapping
  between anomaly type and event type; this would need re-validation if
  a future anomaly type could plausibly span multiple event types.

## Implications for Phase 2d

Every scored event should surface its risk score, severity tier, and
borderline flag as distinct pieces of information — a borderline
"Critical" alert and a confidently-scored "Critical" alert carry
different levels of certainty and should not be presented identically
on the dashboard.
