"""
Train and save ONE final, deployable multi-class model (Phase 2c
prerequisite).

train_multiclass.py (Phase 2a) only performs k-fold cross-validation —
that validates the methodology and produces trustworthy metrics, but it
does not produce a single model artifact you can load later to score new
flows. This script fills that gap: applies the same evidence-based
resampling (Botnet excluded from oversampling, per
config.NO_OVERSAMPLE_CLASSES) to the FULL dataset once, trains final
RF and XGBoost models, and saves them for Phase 2c/2d to load.

Run standalone: python src/train_final_model.py
"""
import joblib
import pandas as pd

from config import CATEGORY_LABELS, MODELS_DIR, NO_OVERSAMPLE_CLASSES, PROCESSED_MULTICLASS_FILE, TARGET_COLUMN
from resample import apply_resampling
from train_multiclass import build_models


def run():
    if not PROCESSED_MULTICLASS_FILE.exists():
        raise FileNotFoundError(f"{PROCESSED_MULTICLASS_FILE} not found — run preprocess_multiclass.py first.")

    df = pd.read_parquet(PROCESSED_MULTICLASS_FILE)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    print(f"Training final model on {len(df):,} rows (full dataset, not a CV fold)")
    print(f"Excluding from oversampling: {[CATEGORY_LABELS[c] for c in NO_OVERSAMPLE_CLASSES]}")

    X_resampled, y_resampled = apply_resampling(X, y, exclude_from_oversampling=NO_OVERSAMPLE_CLASSES)

    models = build_models()
    trained = {}
    for name, model in models.items():
        print(f"\nTraining final {name}...")
        model.fit(X_resampled, y_resampled)
        trained[name] = model
        joblib.dump(model, MODELS_DIR / f"final_{name.lower()}_multiclass.joblib")
        print(f"Saved to {MODELS_DIR}/final_{name.lower()}_multiclass.joblib")

    # Save the exact feature column order — required so Phase 2c/2d code
    # feeds features to the model in the same order it was trained on.
    joblib.dump(X.columns.tolist(), MODELS_DIR / "final_model_feature_columns.joblib")

    print(
        "\nNOTE: these models were trained on the FULL dataset (including "
        "everything used across all 5 CV folds), so their own training "
        "accuracy is NOT a valid performance estimate — use the k-fold "
        "results from train_multiclass.py / evaluate_multiclass.py for "
        "reported metrics. This script exists purely to produce a "
        "deployable artifact for Phase 2c/2d, not a new evaluation."
    )

    return trained


if __name__ == "__main__":
    run()
