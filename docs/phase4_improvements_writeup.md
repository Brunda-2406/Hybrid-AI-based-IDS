# Phase 4 — Attack diversity, temporal behaviour, held-out generators, real-time platform

This phase adds four things on top of Phase 2b/3 without modifying any existing file:

| # | Improvement | Where |
|---|---|---|
| 1 | Multiple independent attack generators (4 mechanisms per scenario; exfiltration along volume / region / resource / frequency) | `attack_generators.py`, `generate_cloud_logs_v2.py` |
| 2 | Temporal behaviour: causal per-user rolling-window features | `temporal_features.py` |
| 3 | Train/test generator separation: Generator A (development) vs Generator B (held-out), paired schedules | `attack_generators.py`, `evaluate_generalization.py` |
| 4 | Real-time pipeline: simulator → queue/API → features → detector → risk → alert store → console → analyst action | `realtime_platform.py`, `rt_*.py`, `event_simulator.py` |

All numbers below come from `evaluate_generalization.py --seeds 5 --users 300` (5 seeds, ~25–50 incidents per variant, `reports/generalization_*_topk.csv`). Results were produced with a scikit-learn autoencoder, **not** the Keras model from Phase 2b, so they are comparable with each other but not with the Phase 2b tables.

## Protocol

```
days 0–31   fit        normal only: detector weights
days 32–39  calibrate  normal only, attack-free: alert threshold = percentile of these errors
days 40–49  dev        attacks from the generator being tuned on: ONLY the percentile is chosen here
days 50–59  test       attacks from Generator A and from Generator B; nothing is tuned here
```

The normal behaviour is generated once per seed and shared; only the attacks differ between A and B, and the (user, day, scenario) slots are identical, so A-vs-B differences are due to attack behaviour alone.

Two protocol decisions were forced by what I found while building this, and matter for how to read the results:

* **Calibration week.** My first version set the threshold from normal rows of the dev window. Windowed features correctly mark ordinary events *right after an attack* as unusual (e.g. an API call after a burst of VM creations has `instances_created_last_1hr` = 100+), which inflated the threshold and suppressed real detections. The threshold now comes from a clean held-out normal week.
* **Attack-context rows.** Normal-labelled events inside or within 1 h after an incident are not counted as false positives (they are reported as `context_flagged`). Without this the temporal features would be penalised for doing their job. The exclusion matters almost only for the temporal features (0.6 context events flagged per run for single-event features vs 44 for temporal), so temporal precision figures depend on this definition; the 8.0 false alarms per 1k above are measured *after* applying it.

## Results (mean ± std over 5 seeds)

Autoencoder (normal-only), threshold tuned on A:

| Features | Evaluated on | Precision | Recall | F1 | Incident recall | False alarms /1k normal events |
|---|---|---|---|---|---|---|
| single-event | A | 0.72 | 0.60 | 0.654 ± 0.026 | 0.92 | 4.1 |
| single-event | **B (held-out)** | 0.77 | 0.83 | 0.796 ± 0.036 | 0.90 | 4.1 |
| temporal | A | 0.58 | 0.60 | 0.589 ± 0.033 | 0.92 | 8.0 |
| temporal | **B (held-out)** | 0.60 | 0.81 | 0.685 ± 0.079 | 0.94 | 8.9 |

Supervised baseline (gradient boosting trained on labelled attacks from one generator):

| Features | Trained on → tested on | F1 | Incident recall |
|---|---|---|---|
| temporal | A → A (in-distribution) | **0.957 ± 0.014** | 1.00 |
| temporal | A → **B (held-out)** | **0.821 ± 0.028** | 0.86 |
| temporal | B → B | 0.972 ± 0.016 | 0.98 |
| temporal | B → A | 0.738 ± 0.019 | 0.96 |
| single-event | A → A / A → B | 0.682 / 0.696 | 0.93 / 0.81 |

### What this supports

1. **Reporting only A→A would have overstated the supervised model.** 0.957 F1 in-distribution drops to 0.821 on held-out behaviour (0.972 → 0.738 in the other direction). That gap is the point of Improvement 3; the autoencoder has no comparable collapse (its weights never saw an attack), though its F1 is lower overall.
2. **Temporal features help a lot when a model can learn from them** (supervised F1 0.68 → 0.96 on A) **but not for the autoencoder in aggregate.** Autoencoder incident recall is unchanged (~0.92) and false alarms roughly double. A reconstruction-based model tends to *reconstruct* a bigger version of normal activity, so a surge in event counts is not always reconstructed badly.
3. **Per-variant, the two detector families are complementary** (incident recall, tuned on A, temporal features):

| Variant | Autoencoder single → temporal | Supervised (trained on A) |
|---|---|---|
| B `home_region_stuffing` (failures from the user's own region/hours) | 0.18 → **1.00** | **0.00** |
| B `api_policy_change` (privilege change through the API) | 1.00 → 1.00 | **0.24** |
| B `low_and_slow` exfiltration | 0.38 → 0.15 | 0.92 |
| A `high_frequency` exfiltration | 0.03 → 0.05 | 1.00 |
| B `slow_miner` | 1.00 → 0.86 | 0.88 |

   Every other variant (21 of 25) is detected at ≥0.95 by the autoencoder in both feature sets. That means **most of my generated attacks are still loud**, and the headline F1 mostly comes from false-alarm rate and a handful of hard variants.

4. A natural next step (not run here) is combining the two detectors, since each catches what the other misses; this fits the "hybrid" framing of the project.

## Real-time platform

`python train_temporal_detector.py` → `python realtime_platform.py` → open `http://127.0.0.1:8780/` → `python event_simulator.py --family B`. `python demo_realtime_pipeline.py` runs the whole chain, including a scripted analyst, in one process.

* The streaming feature store gives **identical** values to the batch code (tested: max difference 1e-13 on features, 4e-12 on scores).
* One alert per incident (merged per user within 30 min), with the top contributing features as evidence, an audit trail of analyst actions (acknowledge / escalate / dismiss / contain / reopen), and automatic re-open if later activity raises the severity.
* Measured on a single CPU core: about 5.8 ms per event, ~170 events/s end to end. A 150-user replay of Generator B (one day plus 24 h warm-up) produced 39 alerts, 11 of which contained injected attack events.
* Security defaults: loopback only, optional shared-secret `X-API-Key`, request-size and batch limits, strict input validation, parameterised SQL, console renders data with `textContent`. No TLS or per-user auth.

## Limitations (please keep these in the report)

* **Generators are authored by the same team.** B is "held-out variants", not real-world attacks. Normal behaviour is also synthetic, so false-alarm numbers are about the simulation, not production.
* **False-alarm volume is high for a SOC**: 4–9 per 1000 normal events, about 14 false alerts per simulated day for 150 users in the demo. Several of those were users touching a resource they had not touched before (a 3% behaviour I deliberately added to normal traffic); I did not break the false alarms down systematically.
* **The percentile was at the top of my grid (99.9) in almost every run**; the calibration week is too short to go finer, and a finer grid might change the picture.
* **Risk scores were not re-validated.** Phase 3's weights and sensitivity analysis were done for the old detector. The new pipeline feeds `score_log_event` a log-compressed error (a heuristic; the raw ratio made nearly everything Critical) and adds an incident roll-up bonus (+3 per extra event, max +15, +5 for multiple scenario types), also unvalidated. Attack-type attribution comes from which feature group contributes most to the error: ~0.64 accurate on A and ~0.94 on B for flagged attacks, so the type label on alerts is indicative only.
* **A log transform was added to count/ratio features** after I found that a handful of normal admin VM events sat 25σ out under raw z-scoring. It applies to both feature sets.
* **Not covered by tests or runs here:** the existing Streamlit dashboard and console (untouched; they can read `alerts.db` or the `/alerts` API); the Keras detector (not used); the analyst console's UI was syntax-checked but not exercised in a browser.
