"""
Train baseline Random Forest and XGBoost models.
Run standalone: python src/train_baseline.py

Requires data/processed/dataset.parquet to exist (run preprocess.py first).
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config import MODELS_DIR, PROCESSED_FILE, RANDOM_SEED, TARGET_COLUMN, TEST_SIZE


def load_processed():
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError("Run preprocess.py first to generate the processed dataset.")
    return pd.read_parquet(PROCESSED_FILE)


def split(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        class_weight="balanced",  # helps with class imbalance even before SMOTE (Phase 2)
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def run():
    df = load_processed()
    X_train, X_test, y_train, y_test = split(df)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    print("\nTraining Random Forest...")
    rf = train_random_forest(X_train, y_train)
    joblib.dump(rf, MODELS_DIR / "random_forest.joblib")

    print("Training XGBoost...")
    xgb = train_xgboost(X_train, y_train)
    joblib.dump(xgb, MODELS_DIR / "xgboost.joblib")

    # Save the split so evaluate.py uses the exact same test set
    joblib.dump((X_train, X_test, y_train, y_test), MODELS_DIR / "train_test_split.joblib")

    print(f"\nModels saved to {MODELS_DIR}/")
    return rf, xgb, (X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    run()
