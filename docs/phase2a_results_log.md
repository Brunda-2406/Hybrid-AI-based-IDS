# Phase 2a Results Log

Internal notes. Not final report language. Covers: SMOTE + multi-class
training, a real performance bottleneck found and fixed, the before/after
SMOTE comparison, and an evidence-driven refinement based on that
comparison.

## 1. What was built

- `src/resample.py` — SMOTETomek/SMOTEENN wrapper with capped
  oversampling, pre-undersampling of oversized classes (performance fix),
  and a per-class oversampling exclusion mechanism.
- `src/train_multiclass.py` — stratified 5-fold CV, resampling applied
  fresh inside each training fold only.
- `src/evaluate_multiclass.py` — controlled before/after comparison
  (same majority cap in both conditions, oversampling toggled) +
  automated variance flagging + automated precision diagnosis.

## 2. Performance fix: Tomek/ENN cleaning bottleneck

First full run stalled indefinitely on fold 1. Root cause: Tomek/ENN's
nearest-neighbor cleaning scales close to quadratically with row count
on this data (measured: `time ≈ 8.3e-9 × n²` seconds). A full ~2M-row
fold would have taken ~9+ hours.

Fix: undersample oversized classes down to `majority_cap=30,000` before
oversampling/cleaning. Verified against real fold-1 class counts:
completed in ~1.9 min/fold, ~15 min total for the full 5-fold run.

## 3. Initial results (5-fold CV, SMOTETomek, all classes oversampled)

| Class | RF Precision | RF Recall | RF F1 | XGB Precision | XGB Recall | XGB F1 |
|---|---|---|---|---|---|---|
| BENIGN | 1.000 | 0.995 | 0.998 | 1.000 | 0.998 | 0.999 |
| Botnet | 0.273 | 0.990 | 0.428 | 0.440 | 0.997 | 0.610 |
| Brute Force | 0.969 | 0.999 | 0.984 | 0.982 | 1.000 | 0.991 |
| DDoS | 0.999 | 0.999 | 0.999 | 0.998 | 1.000 | 0.999 |
| DoS | 0.987 | 0.999 | 0.993 | 0.995 | 1.000 | 0.997 |
| Infiltration | 0.560 | 0.779 | 0.630 | 0.544 | 0.943 | 0.684 |
| PortScan | 0.988 | 0.999 | 0.994 | 0.989 | 0.999 | 0.994 |
| Web Attack | 0.837 | 0.991 | 0.908 | 0.927 | 0.995 | 0.959 |

## 4. Before/after SMOTE comparison — key finding

Ran a controlled comparison: same majority undersampling (cap=30,000) in
both conditions, only toggling whether minorities get SMOTE-oversampled.

**No classes flagged as high-variance** (std/mean recall > 30%),
including Infiltration — despite its tiny sample size (36 total, ~7 per
fold), results were consistent fold-to-fold. This is itself evidence the
numbers are trustworthy, not a lucky/unlucky single split.

**Recall deltas (with SMOTE − without)**:
- Infiltration: **+0.104 (RF), +0.054 (XGBoost)** — genuine improvement
- All other classes, including Botnet: **~0.000** — no meaningful change

**Precision without SMOTE (capped-majority-only baseline)**:
- Botnet: RF 0.361, XGBoost 0.584 — actually *better* than with SMOTE
  (0.273 / 0.440)
- Infiltration: RF 0.453 — worse than with SMOTE (0.560), so SMOTE
  helped Infiltration on both recall and precision

**Diagnosis (confusion matrix breakdown)**: Botnet's false positives came
entirely from BENIGN (no other class contributed), consistent with a
base-rate effect — BENIGN outnumbers Botnet ~1,000:1, so even a tiny
BENIGN misclassification rate produces more false Botnet alarms than
real Botnet instances exist. Oversampling Botnet on top of this made the
classifier more willing to call things Botnet, worsening precision for
no recall benefit (since recall was already ~0.99 without it).

## 5. Refinement: exclude Botnet from oversampling

Based directly on the finding above — not a guess. Added
`exclude_from_oversampling` to `apply_resampling()` and
`config.NO_OVERSAMPLE_CLASSES = [1]` (Botnet). Every other class's
oversampling behavior is unchanged.

**Verified this doesn't break anything**: ran `resample.py`'s self-test
at real fold-1 scale with the exclusion active — Botnet correctly stays
near its original count (1,559 → 1,465, only minor Tomek cleanup, not
boosted toward the 5,000 target), every other class still resamples
normally, and total runtime was slightly faster (104.5s vs 114.3s)
since there's less total data to process.

**Expected effect on the official run**: Botnet precision should recover
toward the no-SMOTE numbers (0.361 RF / 0.584 XGBoost) while keeping
Infiltration's SMOTE-driven gains untouched, since Infiltration isn't in
the exclusion list.

## 6. Final results — refinement confirmed working

Re-ran `train_multiclass.py` with the Botnet exclusion active. Direct
comparison against Section 3's numbers:

| Metric | Before | After | Change |
|---|---|---|---|
| RF Botnet precision | 0.273 | **0.411** | **+0.138** |
| RF Botnet recall | 0.990 | 0.988 | −0.002 |
| RF Botnet F1 | 0.428 | **0.580** | **+0.152** |
| XGB Botnet precision | 0.440 | **0.605** | **+0.165** |
| XGB Botnet recall | 0.997 | 0.994 | −0.003 |
| XGB Botnet F1 | 0.610 | **0.751** | **+0.141** |

Exactly the predicted trade: substantial precision gain, negligible
recall cost. Full final metrics (5-fold CV, refined resampling):

| Class | RF Precision | RF Recall | RF F1 | XGB Precision | XGB Recall | XGB F1 |
|---|---|---|---|---|---|---|
| BENIGN | 1.000 | 0.996 | 0.998 | 1.000 | 0.998 | 0.999 |
| Botnet | 0.411 | 0.988 | 0.580 | 0.605 | 0.994 | 0.751 |
| Brute Force | 0.970 | 0.999 | 0.984 | 0.981 | 1.000 | 0.990 |
| DDoS | 0.999 | 0.999 | 0.999 | 0.999 | 1.000 | 0.999 |
| DoS | 0.986 | 0.999 | 0.992 | 0.995 | 1.000 | 0.997 |
| Infiltration | 0.579 | 0.779 | 0.649 | 0.638 | 0.943 | 0.752 |
| PortScan | 0.988 | 0.999 | 0.994 | 0.989 | 0.999 | 0.994 |
| Web Attack | 0.839 | 0.992 | 0.909 | 0.923 | 0.997 | 0.959 |

**Unplanned bonus finding**: Infiltration precision also improved
(XGBoost: 0.544 → 0.638), despite not being touched by the exclusion —
likely because removing Botnet's synthetic points slightly cleaned up
decision boundaries elsewhere. Worth mentioning as a secondary
observation in the report, without overclaiming direct causation.

**Everything else stayed essentially flat** (BENIGN, Brute Force, DDoS,
DoS, PortScan, Web Attack) — expected, since only Botnet's resampling
treatment changed. This stability is itself evidence the fix was
surgical and didn't destabilize the rest of the model.

**This is the official Phase 2a result set.** Saved to
`reports/fold_results_smote_refined.csv` and
`models/multiclass_smote_refined_confusion_matrices.joblib`.

## 7. Next step (superseded numbering — see below for original plan)

## 7. Model comparison note (relevant for Phase 2c)

XGBoost outperforms RandomForest on the hardest classes — better
Infiltration recall (0.943 vs 0.779), better Botnet precision even
before the fix (0.440 vs 0.273). Worth using XGBoost as the base
classifier for Phase 2c's hybrid model, pending final refined numbers.

## 8. Report framing

This whole sequence — finding the performance bottleneck, running a
controlled comparison instead of a naive before/after, diagnosing
precisely why Botnet's precision was weak, and making a targeted,
evidence-backed fix rather than a blanket change — is exactly the kind
of methodological rigor worth documenting explicitly in the report and
viva, not smoothing over. It also directly motivates Phase 2c's
risk-scoring layer: single-flow classification has a demonstrated
precision weakness for at least one attack category, which a layer
requiring sustained anomalous signal (or combining with Phase 2b's
cloud-log anomaly detection) is specifically designed to address.

## 9. Files and version control note

- `src/resample.py`, `src/train_multiclass.py`, `src/evaluate_multiclass.py`,
  `src/config.py` — code, safe to commit
- `reports/fold_results_smote_refined.csv` (after re-running) — safe to commit
- `models/*.joblib` files — **git-ignored**, share directly with the team
  (Drive/etc.), not via git
