"""
Evaluate trained models: accuracy, precision, recall, F1, confusion matrix,
ROC/AUC, and feature importance.

Run standalone: python src/evaluate.py
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
)
from sklearn.neighbors import NearestNeighbors

from config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR


def load_artifacts():
    rf = joblib.load(MODELS_DIR / "random_forest.joblib")
    xgb = joblib.load(MODELS_DIR / "xgboost.joblib")
    X_train, X_test, y_train, y_test = joblib.load(MODELS_DIR / "train_test_split.joblib")
    return rf, xgb, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test, name: str):
    y_pred = model.predict(X_test)
    print(f"\n{'=' * 50}\n{name}\n{'=' * 50}")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {name}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)

    # ROC curve (binary case; for multi-class Phase 2, use one-vs-rest)
    if len(set(y_test)) == 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
        ax.set_title(f"ROC Curve — {name}")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / f"roc_curve_{name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close(fig)


def plot_feature_importance(model, feature_names, name: str, top_n: int = 15):
    importances = model.feature_importances_
    idx = importances.argsort()[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=importances[idx], y=[feature_names[i] for i in idx], ax=ax)
    ax.set_title(f"Top {top_n} Feature Importances — {name}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"feature_importance_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)

    # Flag potential leakage: one feature dominating everything is a red
    # flag worth investigating before you report near-100% accuracy.
    top_share = importances[idx[0]] / importances.sum()
    if top_share > 0.5:
        print(
            f"WARNING: '{feature_names[idx[0]]}' accounts for {top_share:.0%} "
            f"of {name}'s importance. Check this isn't a leaky feature "
            f"before reporting accuracy."
        )


def check_train_test_leakage(X_train, X_test, sample_size: int = 3000, near_dup_threshold: float = 1e-6):
    """Check whether train and test sets contain (near-)duplicate flows.

    CIC-IDS2017 flows are captured in bursts (many DDoS/PortScan packets
    within seconds of each other), so it's common for near-identical flows
    to land on both sides of a random split. A model can then "pass" the
    test set partly by memorizing flows nearly identical to ones it saw
    in training, rather than learning to generalize — this is a common,
    under-reported issue on this dataset.

    Runs two checks:
      1. Exact duplicate rows shared between train and test.
      2. Near-duplicate check: for a random sample of test rows, find the
         nearest neighbor in train (Euclidean distance on standardized
         features) and report how many are near-zero distance.
    """
    print(f"\n{'=' * 50}\nTrain/Test Leakage Check\n{'=' * 50}")

    # --- Exact duplicates -------------------------------------------------
    merged = X_train.merge(X_test, how="inner")
    exact_dupes = len(merged)
    print(f"Exact duplicate rows shared between train and test: {exact_dupes:,}")
    if exact_dupes > 0:
        print(
            "  WARNING: identical flows appear in both train and test. "
            "This inflates test accuracy artificially — consider "
            "deduplicating before splitting, or splitting by time/burst "
            "instead of randomly."
        )

    # --- Near-duplicates (sampled nearest-neighbor distance) --------------
    rng = np.random.RandomState(RANDOM_SEED)
    sample_idx = rng.choice(len(X_test), size=min(sample_size, len(X_test)), replace=False)
    X_test_sample = X_test.iloc[sample_idx]

    # Standardize so features on different scales (e.g. Flow Duration vs
    # flag counts) don't dominate the distance calculation.
    mean = X_train.mean()
    std = X_train.std().replace(0, 1)  # avoid divide-by-zero on constant columns
    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test_sample - mean) / std

    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1)
    nn.fit(X_train_scaled)
    distances, _ = nn.kneighbors(X_test_scaled)

    near_dup_count = (distances.ravel() < near_dup_threshold).sum()
    near_dup_pct = near_dup_count / len(sample_idx) * 100
    print(
        f"Near-duplicate test flows (nearest train neighbor within "
        f"{near_dup_threshold}): {near_dup_count:,} / {len(sample_idx):,} "
        f"sampled ({near_dup_pct:.1f}%)"
    )
    print(f"Median nearest-neighbor distance (standardized): {np.median(distances):.4f}")

    if near_dup_pct > 5:
        print(
            "  WARNING: a meaningful share of test flows have a near-"
            "identical match in train. High accuracy may partly reflect "
            "memorized burst patterns rather than generalization. Worth "
            "reporting this caveat, or trying a time-based split instead "
            "of a random split as a robustness check."
        )
    else:
        print("  Looks reasonable — no strong evidence of train/test burst leakage.")


def run():
    rf, xgb, X_train, X_test, y_train, y_test = load_artifacts()

    evaluate_model(rf, X_test, y_test, "Random Forest")
    evaluate_model(xgb, X_test, y_test, "XGBoost")

    check_train_test_leakage(X_train, X_test)

    plot_feature_importance(rf, X_train.columns.tolist(), "Random Forest")
    plot_feature_importance(xgb, X_train.columns.tolist(), "XGBoost")

    print(f"\nAll plots saved to {REPORTS_DIR}/")


if __name__ == "__main__":
    run()
