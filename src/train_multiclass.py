"""
Stratified k-fold multi-class training pipeline (Phase 2a, Sub-task 2).

Trains RF + XGBoost using 5-fold stratified cross-validation. Resampling
(SMOTETomek) is applied INSIDE each training fold only — never on the full
dataset before splitting. See docs/phase2a_task_brief.md, decision #3.

Uses config.NO_OVERSAMPLE_CLASSES by default (currently: Botnet) — this is
an evidence-based refinement from the Phase 2a before/after comparison,
not a default guess. See docs/phase2a_results_log.md for the numbers that
justified it.

Run standalone: python src/train_multiclass.py

NOTE ON RUNTIME: the full dataset is ~2.5M rows. Use quick_test() first to
confirm the pipeline runs end-to-end on a small sample before committing
to the full run (~15-20 min expected based on prior runs).
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from config import (
    CATEGORY_LABELS,
    MODELS_DIR,
    NO_OVERSAMPLE_CLASSES,
    PROCESSED_MULTICLASS_FILE,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from resample import apply_resampling

N_SPLITS = 5


def load_multiclass_data(sample_frac: float = None, min_samples_per_class: int = 10):
    """Load the multi-class dataset. sample_frac lets you work with a
    smaller random sample for fast iteration. min_samples_per_class
    guarantees rare classes (Infiltration!) don't get sampled down to
    0-1 rows, which would defeat the purpose of a sanity check."""
    if not PROCESSED_MULTICLASS_FILE.exists():
        raise FileNotFoundError(
            f"{PROCESSED_MULTICLASS_FILE} not found — run preprocess_multiclass.py first."
        )
    df = pd.read_parquet(PROCESSED_MULTICLASS_FILE)

    if sample_frac is not None:
        # Explicit loop + concat, not groupby(...).apply(...) — that
        # silently dropped the grouping column in some pandas versions
        # when tested during development.
        sampled_groups = []
        for cls, group in df.groupby(TARGET_COLUMN):
            n = max(int(round(len(group) * sample_frac)), min(min_samples_per_class, len(group)))
            sampled_groups.append(group.sample(n=n, random_state=RANDOM_SEED))
        df = pd.concat(sampled_groups, ignore_index=True)
        print(f"Using ~{sample_frac:.0%} sample for quick testing (min {min_samples_per_class}/class): {len(df):,} rows")
        print(df[TARGET_COLUMN].value_counts().sort_index())

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def build_models():
    rf = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1, class_weight="balanced"
    )
    xgb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        random_state=RANDOM_SEED, eval_metric="mlogloss", n_jobs=-1,
    )
    return {"RandomForest": rf, "XGBoost": xgb}


def run_kfold_training(
    X, y,
    use_resampling: bool = True,
    resample_method: str = "smotetomek",
    n_splits: int = N_SPLITS,
    exclude_from_oversampling: list = None,
):
    """Run stratified k-fold CV, optionally with resampling inside each
    training fold. exclude_from_oversampling defaults to
    config.NO_OVERSAMPLE_CLASSES (Botnet) when not explicitly overridden
    — pass an empty list to disable the exclusion for comparison runs."""
    if exclude_from_oversampling is None:
        exclude_from_oversampling = NO_OVERSAMPLE_CLASSES

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    class_labels = sorted(y.unique())

    records = []
    confusion_matrices = {
        name: np.zeros((len(class_labels), len(class_labels)), dtype=int)
        for name in build_models()
    }

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n{'=' * 60}\nFold {fold_idx}/{n_splits} (resampling={'on' if use_resampling else 'off'})\n{'=' * 60}")
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        if use_resampling:
            X_train_fit, y_train_fit = apply_resampling(
                X_train, y_train, method=resample_method,
                exclude_from_oversampling=exclude_from_oversampling,
            )
        else:
            X_train_fit, y_train_fit = X_train, y_train

        models = build_models()
        for model_name, model in models.items():
            start = time.time()
            model.fit(X_train_fit, y_train_fit)
            y_pred = model.predict(X_val)
            elapsed = time.time() - start

            precision, recall, f1, support = precision_recall_fscore_support(
                y_val, y_pred, labels=class_labels, zero_division=0
            )
            for i, cls in enumerate(class_labels):
                records.append({
                    "fold": fold_idx,
                    "model": model_name,
                    "class": cls,
                    "class_name": CATEGORY_LABELS[cls],
                    "precision": precision[i],
                    "recall": recall[i],
                    "f1": f1[i],
                    "support": int(support[i]),
                    "resampled": use_resampling,
                })

            cm = confusion_matrix(y_val, y_pred, labels=class_labels)
            confusion_matrices[model_name] += cm

            print(f"  {model_name}: fit+predict in {elapsed:.1f}s")

    results_df = pd.DataFrame(records)
    return results_df, confusion_matrices, class_labels


def quick_test():
    print("### QUICK TEST — 2% sample, confirming the pipeline runs end-to-end ###\n")
    X, y = load_multiclass_data(sample_frac=0.02)
    results_df, confusion_matrices, class_labels = run_kfold_training(X, y, use_resampling=True, n_splits=3)
    print("\nQuick test completed without errors.")
    print(results_df.groupby(["model", "class_name"])[["precision", "recall", "f1"]].mean())
    return results_df


def run():
    X, y = load_multiclass_data()
    print(f"Loaded {X.shape[0]:,} rows, {X.shape[1]} features, {y.nunique()} classes")
    print(f"Excluded from oversampling: {[CATEGORY_LABELS[c] for c in NO_OVERSAMPLE_CLASSES]} (evidence-based, see docs/phase2a_results_log.md)")

    results_df, confusion_matrices, class_labels = run_kfold_training(X, y, use_resampling=True)

    results_path = REPORTS_DIR / "fold_results_smote_refined.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved fold-level results to {results_path}")

    joblib.dump(
        {"confusion_matrices": confusion_matrices, "class_labels": class_labels},
        MODELS_DIR / "multiclass_smote_refined_confusion_matrices.joblib",
    )
    print(f"Saved confusion matrices to {MODELS_DIR}/multiclass_smote_refined_confusion_matrices.joblib")

    print("\n--- Mean per-class metrics across folds (with refined resampling) ---")
    print(results_df.groupby(["model", "class_name"])[["precision", "recall", "f1"]].mean().round(3))

    return results_df, confusion_matrices, class_labels


if __name__ == "__main__":
    run()
