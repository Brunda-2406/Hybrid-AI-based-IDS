"""
Multi-class preprocessing for Phase 2a — combines all 8 CIC-IDS2017 daily
subsets and maps raw attack labels down to clean categories: BENIGN, DDoS,
PortScan, DoS, Brute Force, Botnet, Web Attack, Infiltration.

Kept separate from preprocess.py (the validated Phase 1 script) so Phase 1
results stay untouched and reproducible.

Run standalone: python src/preprocess_multiclass.py

Requires all 8 raw CSVs in data/raw/ (see README for download instructions).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import ALL_RAW_FILES, CATEGORY_KEYWORDS, PROCESSED_MULTICLASS_FILE, TARGET_COLUMN
from load_data import load_raw_csvs
from preprocess import LEAKY_OR_USELESS_COLUMNS


def map_label_to_category(raw_label: str) -> str:
    """Map a raw CIC-IDS2017 label string to a clean category using
    keyword matching (robust against the encoding corruption these CSVs
    are known for, e.g. mangled en-dashes in 'Web Attack – XSS')."""
    label_lower = str(raw_label).lower().strip()
    for keyword, category in CATEGORY_KEYWORDS:
        if keyword in label_lower:
            return category
    return "UNMAPPED"


def inspect_raw_labels(df: pd.DataFrame) -> None:
    """Print every unique raw label found, so the team can eyeball this
    before trusting the automated mapping — catches new/unexpected label
    strings (e.g. a dataset version with different spelling)."""
    print("--- Unique raw labels found across all files ---")
    for label, count in df[TARGET_COLUMN].value_counts().items():
        mapped = map_label_to_category(label)
        flag = "  <-- UNMAPPED, will be dropped!" if mapped == "UNMAPPED" else ""
        print(f"  {label!r}: {count:,} -> {mapped}{flag}")


def apply_category_mapping(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Category"] = df[TARGET_COLUMN].apply(map_label_to_category)

    unmapped = df[df["Category"] == "UNMAPPED"]
    if len(unmapped) > 0:
        print(
            f"\nWARNING: {len(unmapped):,} rows had labels that didn't match "
            f"any keyword and will be dropped. Unmapped raw labels: "
            f"{unmapped[TARGET_COLUMN].unique().tolist()}"
        )
        print(
            "If these look like real categories, add a keyword for them "
            "to CATEGORY_KEYWORDS in config.py rather than silently losing "
            "the rows."
        )
        df = df[df["Category"] != "UNMAPPED"]

    df = df.drop(columns=[TARGET_COLUMN]).rename(columns={"Category": TARGET_COLUMN})
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    cols_to_drop = [c for c in LEAKY_OR_USELESS_COLUMNS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped columns: {cols_to_drop}")

    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna()
    print(f"Dropped {before - len(df):,} rows with NaN/inf values")

    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df):,} duplicate rows")

    return df


def report_class_balance(df: pd.DataFrame) -> None:
    print("\n--- Final class distribution ---")
    counts = df[TARGET_COLUMN].value_counts()
    print(counts)

    imbalance_ratio = counts.max() / counts.min()
    print(f"\nImbalance ratio (largest/smallest class): {imbalance_ratio:.1f}x")
    if imbalance_ratio > 100:
        print(
            "  Severe imbalance — SMOTE alone may not be enough for the "
            "smallest classes. Consider SMOTE + undersampling the majority "
            "(e.g. SMOTEENN/SMOTETomek), and report per-class recall, not "
            "just overall accuracy, once models are trained."
        )


def encode_labels(df: pd.DataFrame):
    le = LabelEncoder()
    df[TARGET_COLUMN] = le.fit_transform(df[TARGET_COLUMN])
    print("\nCategory encoding:")
    for i, cls in enumerate(le.classes_):
        print(f"  {i} -> {cls}")
    return df, le


def run():
    print("Loading all 8 daily subsets (this is a larger load than Phase 1)...")
    df = load_raw_csvs(ALL_RAW_FILES)

    inspect_raw_labels(df)
    df = apply_category_mapping(df)
    df = clean(df)
    report_class_balance(df)
    df, label_encoder = encode_labels(df)

    df.to_parquet(PROCESSED_MULTICLASS_FILE, index=False)
    print(f"\nSaved multi-class dataset to {PROCESSED_MULTICLASS_FILE}")
    print(f"Final shape: {df.shape}")

    return df, label_encoder


if __name__ == "__main__":
    run()
