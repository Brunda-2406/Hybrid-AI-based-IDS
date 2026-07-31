# Phase 2a Task Brief — SMOTE + Multi-Class Classification

**Project**: Hybrid AI-Based Intrusion Detection & Risk Analytics Framework
**Input**: `data/processed/dataset_multiclass.parquet` (already built, verified)
**Owner overall**: Brunda A S — but split below so all 4 can work in parallel this sprint.

---

## Context (paste this into a fresh chat if working separately)

We have a cleaned, multi-class CIC-IDS2017 dataset with 8 categories:

```
BENIGN          2,095,057
DoS               193,756
DDoS              128,014
PortScan           90,694
Brute Force         9,150
Web Attack           2,143
Botnet               1,948
Infiltration            36
```

Label encoding: `0=BENIGN, 1=Botnet, 2=Brute Force, 3=DDoS, 4=DoS, 5=Infiltration, 6=PortScan, 7=Web Attack`

Imbalance ratio (largest/smallest): **58,196x**. Infiltration has only 36 total
samples — this is a known, accepted limitation of CIC-IDS2017 itself, not a
pipeline bug. We're choosing to **include** Infiltration rather than drop it
(it demonstrates handling severe imbalance, which is part of this project's
value proposition), but every result involving it must carry an explicit
sample-size caveat.

Existing pipeline pattern to follow (for code style/structure consistency):
`src/config.py`, `src/load_data.py`, `src/preprocess_multiclass.py`,
`src/train_baseline.py`, `src/evaluate.py`.

## Locked decisions (do not deviate without discussing as a team)

1. **Resampling method**: `SMOTETomek` or `SMOTEENN` (imbalanced-learn), not
   plain SMOTE — the imbalance is too severe and multi-modal (one huge
   majority, one large minority, several tiny ones) for plain SMOTE alone.
2. **Evaluation method**: Stratified 5-fold cross-validation, not a single
   train/test split — a single split gives Infiltration ~7 test samples,
   too unstable to report as one number. Report mean ± std per fold instead.
3. **CRITICAL — resampling must happen INSIDE each training fold only**,
   never on the full dataset before splitting. Applying SMOTE before the
   split lets synthetic points "leak" information about validation-fold
   samples into training (near-duplicate synthetic neighbors), which
   would silently inflate every metric — the same leakage principle from
   Phase 1's `check_train_test_leakage()`, but baked into resampling
   order this time, not split order.
4. **k_neighbors must be set per-class, per-fold**: default `k_neighbors=5`
   needs 6+ samples in a class. Infiltration will have ~29 samples in a
   4-fold training portion — use `k_neighbors=min(5, n_minority_samples-1)`,
   and if that's ≤0, log it and skip resampling for that class in that fold
   rather than crashing.
5. **Report per-class metrics as the headline, not aggregate accuracy** —
   given the imbalance, a model predicting only BENIGN/DoS/DDoS well could
   still show ~95%+ accuracy while failing every minority class. Precision/
   recall/F1 per class, averaged across folds, is the real result.
6. **`random_state=42`** everywhere, matching the rest of the codebase.

---

## Sub-task 1 — Resampling module (Brunda)

**File**: `src/resample.py`

Build a function `apply_resampling(X_train, y_train, method="smotetomek")`
that:
- Wraps `imblearn.combine.SMOTETomek` and `imblearn.combine.SMOTEENN`
  behind a single interface (method param picks which)
- Automatically computes a safe `k_neighbors` per call based on the
  smallest class present in `y_train` (see decision #4 above)
- Prints per-class counts before and after resampling, so it's visually
  obvious what happened to each class
- Handles the Infiltration edge case explicitly — don't let it crash the
  whole pipeline if a fold's minority count is too small; log and continue

**Deliverable**: `resample.py` + a short test script/notebook cell showing
it running successfully on the real multi-class dataset, including the
Infiltration class specifically.

---

## Sub-task 2 — Stratified k-fold training pipeline (Harshini)

**File**: `src/train_multiclass.py`

Build a manual `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
loop (not `sklearn.model_selection.cross_val_score` — it doesn't play
cleanly with imbalanced-learn resamplers) that, per fold:
1. Splits into train/validation
2. Calls `resample.py`'s function on the **training portion only**
3. Trains RF and XGBoost (same hyperparameters as `train_baseline.py`,
   adjusted for 8 classes instead of 3)
4. Predicts on the untouched validation fold
5. Stores per-class precision/recall/F1 for that fold

**Deliverable**: `train_multiclass.py` that outputs a results structure
(list of dicts or DataFrame) with one row per fold × model × class,
ready for aggregation.

---

## Sub-task 3 — Aggregation + comparison reporting (Harshitha)

**File**: `src/evaluate_multiclass.py`

Using Sub-task 2's fold-level results:
- Aggregate into **mean ± std** per class per model across the 5 folds
- Build a **before/after SMOTE comparison table**: run the same k-fold
  loop without resampling too, so you can show "minority-class recall
  went from X to Y with resampling" — this is the concrete evidence
  Phase 2a is supposed to produce
- Flag any class (expect Infiltration) where std is unusually high
  relative to mean — that's the signal the metric is unstable due to
  sample size, and it must be called out in the write-up, not hidden
- Aggregate confusion matrices across folds for a final combined view

**Deliverable**: a results table (CSV or markdown) + aggregated confusion
matrix plots, saved to `reports/`.

---

## Sub-task 4 — Documentation + notebook (Trupthi)

**File**: `notebooks/Phase2a_Results.ipynb` + `docs/phase2a_results_log.md`

Once Sub-tasks 1–3 have outputs:
- Bar charts: per-class recall/F1, before vs. after SMOTE, with error
  bars showing the std across folds
- Class distribution before/after resampling (one fold, as an example)
- Written summary in the same style as `docs/phase1_results_log.md`:
  concrete numbers, honest interpretation, explicit Infiltration
  sample-size caveat stated in the same sentence as its metric, not a
  footnote
- A short "what this means for Phase 2c" note — since the hybrid model
  will build on whichever model (RF or XGBoost) performs better here

**Deliverable**: notebook + results log doc, ready to hand to Brunda for
Phase 2c (hybrid model + risk scoring).

---

## Sequencing note

Sub-tasks 1 and 2 are sequential (2 needs 1's function to exist first) —
Brunda should share `resample.py` with Harshini as soon as it's working,
even before polishing it. Sub-tasks 3 and 4 depend on 2's output existing.
If this genuinely runs in parallel, expect Harshitha and Trupthi to have
some idle/prep time waiting on upstream pieces — worth using that time to
read `imbalanced-learn`'s SMOTETomek docs and sketch chart layouts
respectively, so there's no dead time once their inputs land.


