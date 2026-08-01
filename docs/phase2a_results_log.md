# Phase 2a Results Log (Interim — Brunda's SMOTE + Multi-Class Training)

Internal notes, captured immediately after the first successful full run.
Not final report language. This is the "capture now" step — Harshitha
(Sub-task 3) and Trupthi (Sub-task 4) will build on this for the formal
before/after comparison and polished write-up.

## 1. What was built

- `src/resample.py` — SMOTETomek/SMOTEENN wrapper with capped oversampling
  (prevents flooding tiny classes like Infiltration with mostly-synthetic
  data) and pre-undersampling of oversized classes to keep the Tomek/ENN
  cleaning step computationally tractable.
- `src/train_multiclass.py` — stratified 5-fold CV, resampling applied
  fresh inside each training fold only (never before the split — see
  `docs/phase2a_task_brief.md` decision #3 for why).

## 2. A real performance problem, found and fixed

First attempt at a full run stalled indefinitely on fold 1. Root cause:
Tomek/ENN's nearest-neighbor cleaning step scales close to quadratically
with row count on this data (measured directly: `time ≈ 8.3e-9 × n²`
seconds), and a full training fold is ~2M rows — that math works out to
**~9+ hours per fold**, not the expected few minutes.

Fix: undersample oversized classes (BENIGN, DoS, DDoS, PortScan) down to
`majority_cap=30,000` before oversampling/cleaning, rather than letting
the cleaning step process the full ~2M-row fold. This was chosen based on
measured timing at several cap values, not guessed:

| `majority_cap` | Measured/predicted time (5 folds) |
|---|---|
| 100,000 | ~105 min |
| 50,000 | ~33 min |
| **30,000 (used)** | **~13-15 min** |

Verified against the real dataset: full 5-fold run completed in
**~15 minutes** (≈2.4 min resampling + ~25s training per fold).

**Why this is defensible, not a shortcut**: majority_cap=30,000 still
leaves BENIGN's training representation far larger than any minority
class post-resampling (~30K vs 500-30K for others), so the classifier
still sees abundant majority examples. This is a standard practice for
large imbalanced datasets — undersample the huge majority to a workable
size, then oversample/clean the rest — not a compromise on data quality.

## 3. Results (5-fold CV, with SMOTETomek resampling)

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

## 4. Key finding: Botnet precision problem, diagnosed

Both models show near-perfect recall almost everywhere but noticeably
weak precision for Botnet (RF: 0.273, XGB: 0.440). Diagnosed via
confusion matrix breakdown (RandomForest):

```
True BENIGN  -> predicted Botnet: 5,149
True Botnet  -> predicted Botnet: 1,929
```

**No other class contributes false Botnet predictions** — zero
DDoS/DoS/PortScan/Brute Force/Infiltration/Web Attack samples were
misclassified as Botnet. The entire precision problem is BENIGN traffic
crossing the boundary.

**Why this happens (base-rate effect, not a bug)**: BENIGN outnumbers
Botnet by roughly 1,000:1 in the raw data. Even a tiny BENIGN
misclassification rate (~0.25% here) produces more false Botnet alarms
than there are real Botnet instances to find, once SMOTETomek's
minority-boosting makes the classifier more willing to call things
Botnet. This is a mathematical consequence of extreme imbalance meeting
a recall-prioritizing resampling strategy — not a data or code defect.

**Framing for the report**: this is a genuine, demonstrated argument for
why the project's risk-scoring layer (Phase 2c) exists rather than
relying on a raw single-flow classification. A layer that requires
sustained anomalous behavior, or combines this classifier's output with
Harshitha's cloud-log anomaly signal before raising an alert, directly
addresses a weakness this evaluation demonstrated — not just added
complexity for its own sake.

## 5. Model comparison note (relevant for Phase 2c)

XGBoost outperforms RandomForest on the hardest classes:
- Infiltration recall: XGBoost 0.943 vs RF 0.779
- Botnet precision: XGBoost 0.440 vs RF 0.273

Worth using XGBoost as the base classifier for the hybrid model in Phase
2c, pending Harshitha's fuller before/after-SMOTE comparison (Sub-task 3)
in case that changes the picture.

## 6. Open items — handed to Harshitha (Sub-task 3) and Trupthi (Sub-task 4)

- [ ] Run the same confusion-matrix breakdown for XGBoost, confirm same
      BENIGN-only pattern
- [ ] Build the without-resampling baseline for a genuine before/after
      SMOTE comparison (this log only covers the with-resampling run)
- [ ] Aggregate mean ± std across folds properly, flag any class with
      high variance (expect Infiltration, given its small sample size)
- [ ] Decide whether Botnet's `target_count` should be tuned down
      specifically (separate from the global default) to trade some
      recall for better precision — worth testing as a follow-up
      experiment before finalizing Phase 2a
- [ ] Formal write-up in the same voice as `docs/phase1_results_log.md`

## 7. Files produced this step (note on version control)

- `src/resample.py`, `src/train_multiclass.py`, `src/config.py` — code,
  safe to commit to git
- `reports/fold_results_smote.csv` — results table, safe to commit
- `models/multiclass_smote_confusion_matrices.joblib` — **this is
  git-ignored per the project's `.gitignore`** (models/*.joblib is
  excluded, same as Phase 1). Share this file with Harshitha/Trupthi
  directly (Drive, or your team's usual file-sharing channel), not via
  git — otherwise they won't have it to build on.
