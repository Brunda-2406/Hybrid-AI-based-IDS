"""
Evaluate trained models: accuracy, precision, recall, F1, confusion matrix,
ROC/AUC, and feature importance.

Run standalone: python src/evaluate.py
"""
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
)

from config import MODELS_DIR, REPORTS_DIR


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


def run():
    rf, xgb, X_train, X_test, y_train, y_test = load_artifacts()

    evaluate_model(rf, X_test, y_test, "Random Forest")
    evaluate_model(xgb, X_test, y_test, "XGBoost")

    plot_feature_importance(rf, X_train.columns.tolist(), "Random Forest")
    plot_feature_importance(xgb, X_train.columns.tolist(), "XGBoost")

    print(f"\nAll plots saved to {REPORTS_DIR}/")


if __name__ == "__main__":
    run()
