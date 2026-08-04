"""
Before/after SMOTE comparison + aggregation (Phase 2a, Sub-task 3).

Reuses train_multiclass.py's run_kfold_training() rather than duplicating
the training loop. Compares two conditions, both using the SAME majority
undersampling (so majority representation is held constant) — the only
thing that changes is whether minority classes get SMOTE-oversampled:

  - "capped, no oversampling": majority undersampled to majority_cap,
    minorities left at their real (small) counts
  - "capped, with SMOTE": majority undersampled to majority_cap,
    minorities oversampled via SMOTETomek

This isolates what oversampling itself contributes, rather than comparing
against the raw untouched 58,196x imbalance (which would conflate two
different changes into one comparison, and would also reintroduce the
multi-hour runtime problem documented in resample.py / phase2a_results_log.md).

Run standalone: python src/evaluate_multiclass.py

Requires reports/fold_results_smote.csv to exist already (from running
train_multiclass.py), OR will fall back to re-running that condition
itself if the file isn't found — just slower.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import CATEGORY_LABELS, RANDOM_SEED, REPORTS_DIR
from resample import apply_resampling
from train_multiclass import N_SPLITS, build_models, load_multiclass_data

HIGH_VARIANCE_THRESHOLD = 0.3  # std/mean ratio above this gets flagged


def run_capped_kfold(X, y, oversample: bool, majority_cap: int = 30_000, n_splits: int = N_SPLITS):
    """Like train_multiclass.run_kfold_training(), but always applies the
    majority-cap undersampling (via apply_resampling with oversample
    toggled), rather than a plain use_resampling on/off switch. This is
    what makes the before/after comparison controlled — see module
    docstring."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    class_labels = sorted(y.unique())
    records = []
    confusion_matrices = {
        name: np.zeros((len(class_labels), len(class_labels)), dtype=int)
        for name in build_models()
    }

    condition = "with_smote" if oversample else "capped_no_smote"

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n[{condition}] Fold {fold_idx}/{n_splits}")
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        X_train_fit, y_train_fit = apply_resampling(
            X_train, y_train, majority_cap=majority_cap, oversample=oversample
        )

        models = build_models()
        for model_name, model in models.items():
            model.fit(X_train_fit, y_train_fit)
            y_pred = model.predict(X_val)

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
                    "condition": condition,
                })

            cm = confusion_matrix(y_val, y_pred, labels=class_labels)
            confusion_matrices[model_name] += cm

    return pd.DataFrame(records), confusion_matrices, class_labels


def aggregate_with_variance(results_df: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std per (condition, model, class), with a flag for
    classes whose std/mean ratio is high — an unstable metric, most
    likely for tiny-support classes like Infiltration, and something
    that must be reported explicitly rather than averaged away."""
    agg = (
        results_df.groupby(["condition", "model", "class_name"])[["precision", "recall", "f1"]]
        .agg(["mean", "std"])
        .round(3)
    )
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()

    agg["recall_cv"] = (agg["recall_std"] / agg["recall_mean"]).round(2)
    agg["high_variance"] = agg["recall_cv"] > HIGH_VARIANCE_THRESHOLD
    return agg


def build_before_after_table(agg: pd.DataFrame) -> pd.DataFrame:
    """Pivot to put 'capped_no_smote' vs 'with_smote' side by side per
    (model, class), with recall as the headline comparison metric —
    recall matters most here since it directly answers "did resampling
    help catch more of the minority classes we're worried about"."""
    pivoted = agg.pivot_table(
        index=["model", "class_name"],
        columns="condition",
        values=["recall_mean", "recall_std", "precision_mean"],
    )
    pivoted.columns = ["_".join(c) for c in pivoted.columns]
    pivoted = pivoted.reset_index()

    if "recall_mean_with_smote" in pivoted.columns and "recall_mean_capped_no_smote" in pivoted.columns:
        pivoted["recall_delta"] = (
            pivoted["recall_mean_with_smote"] - pivoted["recall_mean_capped_no_smote"]
        ).round(3)

    return pivoted.sort_values(["model", "class_name"])


def diagnose_precision(confusion_matrices: dict, class_labels: list, precision_threshold: float = 0.7):
    """For any class with low precision, print which OTHER true classes
    are contributing false positives — same manual diagnosis done for
    Botnet earlier, generalized so it runs automatically for every weak
    class instead of requiring a one-off script each time."""
    print("\n--- Precision diagnosis (classes below threshold) ---")
    for model_name, cm in confusion_matrices.items():
        totals_predicted = cm.sum(axis=0)
        for j, cls in enumerate(class_labels):
            predicted_total = totals_predicted[j]
            true_positive = cm[j, j]
            if predicted_total == 0:
                continue
            precision = true_positive / predicted_total
            if precision < precision_threshold:
                print(f"\n{model_name} — {CATEGORY_LABELS[cls]} precision = {precision:.3f}")
                for i, true_cls in enumerate(class_labels):
                    fp = cm[i, j]
                    if i != j and fp > 0:
                        print(f"  True {CATEGORY_LABELS[true_cls]:15} -> predicted {CATEGORY_LABELS[cls]}: {fp:,}")


def run():
    X, y = load_multiclass_data()
    print(f"Loaded {X.shape[0]:,} rows, {X.shape[1]} features, {y.nunique()} classes")

    # Condition 1: capped majority, no oversampling
    results_no_smote, cm_no_smote, class_labels = run_capped_kfold(X, y, oversample=False)
    results_no_smote.to_csv(REPORTS_DIR / "fold_results_capped_no_smote.csv", index=False)

    # Condition 2: capped majority, with SMOTE — reuse existing results
    # if train_multiclass.py already produced them, to avoid re-running
    # the expensive part.
    existing_smote_path = REPORTS_DIR / "fold_results_smote.csv"
    if existing_smote_path.exists():
        print(f"\nFound existing {existing_smote_path} — reusing instead of re-running.")
        results_smote = pd.read_csv(existing_smote_path)
        results_smote["condition"] = "with_smote"
        cm_smote = None  # not recomputed; diagnosis below only covers no-smote condition unless re-run
    else:
        results_smote, cm_smote, _ = run_capped_kfold(X, y, oversample=True)
        results_smote.to_csv(existing_smote_path, index=False)

    combined = pd.concat([results_no_smote, results_smote], ignore_index=True)
    combined_path = REPORTS_DIR / "fold_results_before_after_smote.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nSaved combined before/after results to {combined_path}")

    agg = aggregate_with_variance(combined)
    agg_path = REPORTS_DIR / "phase2a_aggregated_metrics.csv"
    agg.to_csv(agg_path, index=False)
    print(f"Saved aggregated mean+-std metrics to {agg_path}")

    print("\n--- Classes flagged as high-variance (std/mean recall > {:.0%}) ---".format(HIGH_VARIANCE_THRESHOLD))
    flagged = agg[agg["high_variance"]]
    if len(flagged) > 0:
        print(flagged[["condition", "model", "class_name", "recall_mean", "recall_std", "recall_cv"]])
    else:
        print("None.")

    before_after = build_before_after_table(agg)
    before_after_path = REPORTS_DIR / "phase2a_before_after_comparison.csv"
    before_after.to_csv(before_after_path, index=False)
    print(f"\nSaved before/after comparison table to {before_after_path}")
    print(before_after)

    diagnose_precision(cm_no_smote, class_labels)

    return combined, agg, before_after


if __name__ == "__main__":
    run()
