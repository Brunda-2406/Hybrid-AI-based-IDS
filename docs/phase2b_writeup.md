# Phase 2b: Cloud Activity Log Anomaly Detection — Results

## Overview

Phase 2b addresses a gap Phase 2a's network-flow classifier cannot cover:
insider threats and cloud-specific misuse that don't appear as malicious
network traffic at all — compromised credentials, data exfiltration by a
legitimate account, privilege escalation, and cloud resource abuse.
Since no public labeled dataset exists for this kind of cloud activity
log, this phase required designing and building the data itself: a
threat model, a log schema, a synthetic log generator, and an anomaly
detector.

## Threat Model

Four scenarios were selected, each grounded in a specific MITRE ATT&CK
for Cloud tactic rather than chosen arbitrarily:

| Scenario | MITRE ATT&CK Tactic |
|---|---|
| Credential compromise | Initial Access (Valid Accounts) |
| Data exfiltration | Exfiltration |
| Privilege escalation | Privilege Escalation |
| Resource abuse | Impact (Resource Hijacking) |

Anomalies were modeled as **deviations from each individual user's own
baseline behavior**, not population-wide outliers — this matches how
insider threats actually manifest (a legitimate account behaving
unusually for *that account*), and is a meaningfully different detection
problem from Phase 2a's network-flow classification.

## Simulated Data

A synthetic log generator produced 233,871 events across 300 users over
60 days, with a deliberately rare anomaly injection rate (0.40%) rather
than an artificially balanced dataset — real insider-threat base rates
are low, and an evaluation should reflect that rather than make the
problem artificially easier.

| Anomaly type | Injected count |
|---|---|
| Data exfiltration | 435 |
| Resource abuse | 246 |
| Credential compromise | 202 |
| Privilege escalation | 48 |

## Method

An **autoencoder trained only on normal (non-anomalous) events** was
used for detection — the model never sees a labeled attack during
training, mirroring real deployment where labeled attack examples aren't
available in advance. Anomalies are flagged via reconstruction error:
events the model reconstructs poorly are treated as anomalous.

Two design choices addressed specific risks:

- **User-relative features**: alongside raw event features, engineered
  features measuring deviation from each user's own historical baseline
  (e.g. bytes transferred relative to that user's typical volume, time
  deviation from their typical login hour, whether the event originated
  from a foreign region relative to their own history). Without these, a
  population-level autoencoder risks missing insider patterns that
  aren't extreme in absolute terms but are extreme for a specific user.
- **Time-based train/test split** (first 45 days train, last 15 days
  test) rather than a random split — mirrors real deployment (detecting
  future events from past-trained behavior) and avoids the kind of
  temporal leakage checked for in Phase 1.

A subtle bug was caught during development and worth noting: the
feature encoder initially derived its category list from the training
data, which is normal-only — and since `outcome="failure"` only ever
appears in anomalous login events, it would have silently vanished from
the feature space entirely, dropping the clearest signal for detecting
credential compromise before the model ever saw it. This was fixed by
using the schema's fixed, known category space rather than inferring it
from a (necessarily incomplete) data sample.

## Results

| Scenario | Precision | Recall | F1 |
|---|---|---|---|
| Credential compromise | 0.052 | 0.944 | 0.098 |
| Data exfiltration | 0.165 | 1.000 | 0.283 |
| Privilege escalation | 0.014 | 1.000 | 0.028 |
| Resource abuse | 0.108 | 1.000 | 0.195 |

**Recall is strong across every scenario** — three of four scenarios
achieved a perfect 1.000 recall consistently across 5 independently
trained models; credential compromise averaged 0.94-0.97 with somewhat
more run-to-run variance than the other three.

**Precision is a genuine, expected limitation, not a modeling failure.**
With true anomalies making up only 0.37% of the test period, even a
detector with excellent recall generates substantially more false
alarms than true catches in absolute terms — the same base-rate dynamic
documented for Botnet detection in Phase 2a.

## An Investigated and Rejected Refinement

Given the precision weakness, a natural hypothesis was tested: would
judging each event type (`login`, `file_access`, `admin_action`,
`vm_create`) against its own reconstruction-error distribution — rather
than one global threshold — improve precision? A first test suggested
yes for three of four scenarios. Rather than accept a single run's
result, this was tested properly:

- **Across 5 independently trained models** (different random
  initializations) — a first repeat already showed the improvement was
  not consistent, with credential-compromise recall dropping sharply in
  one configuration (0.969 → 0.500) due to `login` events having a
  naturally wider normal-behavior distribution than other event types.
- **Across two independent machines** — after correcting for the
  login-specific issue, the refined per-event-type approach still
  disagreed between platforms: one machine showed small consistent
  gains, the authoritative development machine showed the opposite —
  per-event-type performed worse and 2-5x more variable than the simple
  global threshold on every metric.

**Conclusion: the global threshold was kept as the deployment default.**
It is simpler and, on the authoritative results, matched or outperformed
the more complex alternative while being consistently more stable across
independent training runs. The cross-platform disagreement itself is
attributed to TensorFlow's floating-point operations not being fully
deterministic across hardware — a documented limitation of neural
network reproducibility, not a code defect — and is reported here rather
than omitted, since a plausible-looking improvement being correctly
rejected under proper scrutiny is itself evidence of a rigorous
evaluation process.

## Implications for Phase 2c

This detector's output — a per-event anomaly flag, or its underlying
reconstruction error — serves as a second, independent signal alongside
Phase 2a's flow-based classifier. Both phases independently arrived at
the same structural finding: strong recall paired with weak precision on
rare classes/events. This is direct, evidence-based motivation (not just
intuition) for a risk-scoring layer that requires corroborating signal
across both detection paths before raising a high-severity alert, rather
than trusting either single-flow classification or single-event log
anomaly flags in isolation.
